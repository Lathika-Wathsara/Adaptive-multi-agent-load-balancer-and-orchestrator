# Filename: tests/test_paper_workflow.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Test shared-runtime messaging, evidence, routing, failures and cleanup.

import asyncio
import io
import json

import pytest

from src.common.schemas import AgentResult, Finding, ModelResponse
from src.ingest.models import ParsedPaper, EquationInfo, FigureInfo
from src.orchestrator.paper_workflow import WorkflowState, run_workflow, make_plan


def paper():
    return ParsedPaper(id="test", title="Test paper", references=["Reference A"],
        equation_meta=[EquationInfo(index=0, number="1", latex="a + b = c", source="tex")],
        figure_meta=[FigureInfo(id="Figure 1", path="unused.png", page=1,
                               caption="A result", citing_paragraphs=["A result is 7."])])


class Backend:
    def __init__(self, fail_reviewer=False, slow=False):
        self.calls = []
        self.active = 0
        self.peak = 0
        self.slow = slow
        self.fail_reviewer = fail_reviewer

    async def call_model(self, model, messages, images=None):
        self.calls.append(model)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.slow:
                await asyncio.sleep(20)
            else:
                await asyncio.sleep(0.005)
            if self.fail_reviewer and "Consolidate" in messages[0]["content"]:
                raise RuntimeError("Reviewer model unavailable")
            return ModelResponse(text="Unverified summary of the supplied evidence.",
                                 model_name=model, latency=0.005, tokens_in=10, tokens_out=5)
        finally:
            self.active -= 1


class Adapter:
    def __init__(self, empty=False, unchecked=False):
        self.empty, self.unchecked = empty, unchecked

    async def execute(self, paper, agent, model, client, **options):
        await client.call_model(model, [{"role": "user", "content": agent}])
        if agent == "math_checker":
            return AgentResult(raw_output=json.dumps([{"verdict": "unchecked" if self.unchecked else "ok"}]),
                               findings=[Finding(type="math_flag", severity="low", confidence=0.4, evidence="Check equation 1")])
        return AgentResult(raw_output=json.dumps([{"status": "checked",
            "claims": [] if self.empty else [{"read": 7}], "dropped": []}]))


async def references(paper):
    return AgentResult(raw_output=json.dumps([{"status": "exists"} for _ in paper.references]))


def state(**options):
    backend = options.pop("backend", Backend())
    adapter = options.pop("adapter", Adapter())
    return WorkflowState(paper(), backend, io.StringIO(), io.StringIO(),
                         adapter=adapter, reference_check=references, **options)


def test_agents_exchange_messages_then_reviewer_consolidates():
    s = state()
    report = asyncio.run(run_workflow(s))
    assert report["status"] == "completed"
    assert report["runtime_count"] == 1
    assert len(report["results"]) == 3
    assert report["findings"][0]["finding"]["evidence"] == "Check equation 1"
    assert report["narrative_status"] == "completed"
    assert report["needs_human"] is True
    events = [json.loads(line) for line in s.event_log.getvalue().splitlines()]
    reviewer_dispatch = next(i for i, e in enumerate(events) if e["event"] == "dispatch" and e["recipient"] == "reviewer")
    assert {e["sender"] for e in events[:reviewer_dispatch] if e["event"] == "result"} == {"math", "vision", "references"}
    calls = [json.loads(line) for line in s.call_log.getvalue().splitlines()]
    assert [c["task_type"] for c in calls].count("reviewer") == 1
    assert all(c["task_type"] != "references" for c in calls)
    assert report["active_slots"] == report["queued_calls"] == 0
    assert not s.router.pending


def test_unchecked_math_and_empty_visual_claims_remain_unresolved():
    report = asyncio.run(run_workflow(state(adapter=Adapter(empty=True, unchecked=True))))
    assert report["status"] == "incomplete"
    assert {r["status"] for r in report["unresolved"]} == {"incomplete", "no_checkable_claims"}
    assert report["findings"]


def test_reviewer_failure_preserves_specialist_evidence():
    report = asyncio.run(run_workflow(state(backend=Backend(fail_reviewer=True))))
    assert report["status"] == "incomplete"
    assert report["narrative_status"] == "failed"
    assert report["findings"]
    assert len(report["results"]) == 3


def test_specialist_timeouts_release_pool_and_reach_reviewer():
    s = state(backend=Backend(slow=True), task_timeout=0.02, reviewer_model=None)
    report = asyncio.run(run_workflow(s))
    assert report["status"] == "incomplete"
    assert sum(r["status"] == "timeout" for r in report["results"]) == 2
    assert report["active_slots"] == report["queued_calls"] == 0
    assert not s.router.pending


def test_overall_timeout_drains_calls_and_preserves_partial_results():
    s = state(backend=Backend(slow=True))
    report = asyncio.run(run_workflow(s, workflow_timeout=0.03))
    assert report["status"] == "timeout"
    assert len(report["results"]) == 3
    assert report["active_slots"] == report["queued_calls"] == 0
    assert not s.router.pending
    assert not s.work


def test_external_cancellation_drains_pool():
    async def scenario():
        s = state(backend=Backend(slow=True))
        task = asyncio.create_task(run_workflow(s))
        while not s.pool.active_total:
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert s.pool.active_total == sum(s.pool.queue_counts.values()) == 0
        assert not s.router.pending
    asyncio.run(scenario())


def test_budget_rejection_is_visible_and_no_specialist_model_called():
    from src.orchestrator.experiment_router import MODEL_PAIRS
    estimates = {k: {m: {"task_seconds": 1, "cost_seconds": 1} for m in pair}
                 for k, pair in MODEL_PAIRS.items()}
    backend = Backend()
    s = state(backend=backend, policy="cost-aware", calibration=estimates, budget=0,
              reviewer_model=None)
    report = asyncio.run(run_workflow(s))
    assert sum(r["status"] == "budget_rejected" for r in report["results"]) == 2
    assert backend.calls == []
    assert report["specialist_cost_proxy_seconds"] == 0
    assert not s.router.pending


def test_reference_failure_does_not_become_a_fake_reference():
    async def failed(paper):
        raise RuntimeError("Search unavailable")
    s = state(reviewer_model=None)
    s.reference_check = failed
    report = asyncio.run(run_workflow(s))
    refs = next(r for r in report["results"] if r["kind"] == "references")
    assert refs["status"] == "failed"
    assert "agent_result" not in refs
    assert not any(f["finding"]["type"] == "fake_reference" for f in report["findings"])


def test_plan_rejects_negative_counts_and_empty_papers():
    with pytest.raises(ValueError):
        make_plan(paper(), -1)
    with pytest.raises(ValueError, match="No eligible"):
        make_plan(ParsedPaper(id="empty"))


def test_capacity_limits_hold_with_multiple_equations():
    s = state(policy="always-large", reviewer_model=None, figures=0, references=0)
    first = s.plan[0]
    s.plan = [{**first, "task_id": f"task-{i}"} for i in range(5)]
    report = asyncio.run(run_workflow(s))
    assert len(report["results"]) == 5
    assert s.pool.client.backend.peak == 1


def test_isolated_reference_process_cancellation_leaves_no_child(monkeypatch):
    import multiprocessing
    import src.orchestrator.paper_workflow as workflow
    # A picklable target simulates a hung synchronous network operation.
    monkeypatch.setattr(workflow, "_reference_worker", sleeping_worker)
    before = {p.pid for p in multiprocessing.active_children()}
    async def scenario():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(workflow.check_references_isolated(paper()), 0.1)
    asyncio.run(scenario())
    assert {p.pid for p in multiprocessing.active_children()} == before


def sleeping_worker(connection, paper_json):
    import time
    time.sleep(30)


def test_reference_child_uses_real_adapter_without_network_for_empty_selection():
    from src.orchestrator.paper_workflow import check_references_isolated
    result = asyncio.run(check_references_isolated(ParsedPaper(id="empty-refs")))
    assert json.loads(result.raw_output) == []


def test_missing_requested_modality_is_reported():
    s = state(reviewer_model=None)
    s.plan = [t for t in s.plan if t["kind"] != "vision"]
    report = asyncio.run(run_workflow(s))
    assert report["status"] == "incomplete"
    assert report["missing_requested_modalities"] == ["figures"]


def test_two_different_models_share_global_capacity():
    s = state(reviewer_model=None)
    report = asyncio.run(run_workflow(s))
    assert report["status"] == "completed"
    assert s.pool.client.backend.peak == 2


@pytest.mark.parametrize("policy,math_model,vision_model", [
    ("always-small", "deepseek-r1:7b", "gemma3:4b"),
    ("always-large", "qwen3:14b", "qwen2.5vl:7b"),
])
def test_fixed_router_choices_reach_specialists(policy, math_model, vision_model):
    s = state(policy=policy, reviewer_model=None)
    report = asyncio.run(run_workflow(s))
    decisions = {r["kind"]: r["decision"]["model"] for r in report["results"]}
    assert decisions == {"math": math_model, "vision": vision_model, "references": None}
