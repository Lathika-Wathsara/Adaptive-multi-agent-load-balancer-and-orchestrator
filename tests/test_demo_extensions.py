# Filename: tests/test_demo_extensions.py
# Created: 2026-12-01
# Created by: Thulashan
# Purpose: Validate optional novelty/verifier integration, separate costs,
#          embedding capacity, original evidence and cancellation cleanup.

import asyncio
import io
import json
import multiprocessing
import subprocess
import sys
from pathlib import Path

import pytest

from src.common.schemas import AgentResult, Finding, ModelResponse
from src.ingest.models import ParsedPaper, EquationInfo
from src.orchestrator.demo_extensions import (
    DemoExtensions, EMBED_MODEL, MultiModelClient, novelty_isolated,
)
from src.orchestrator.paper_workflow import WorkflowState, run_workflow


class Backend:
    def __init__(self):
        self.models = []

    async def call_model(self, model, messages, images=None):
        self.models.append(model)
        await asyncio.sleep(0.001)
        return ModelResponse(text='{"verdict":"confirmed","reason":"test"}', model_name=model,
                             latency=0.001, tokens_in=1, tokens_out=1)


class Adapter:
    async def execute(self, paper, agent, model, client, **kwargs):
        await client.call_model(model, [{"role": "user", "content": "check"}])
        return AgentResult(findings=[
            Finding(type="math_error", severity="low", confidence=0.9, evidence="Equation (1): high"),
            Finding(type="math_unsure", severity="low", confidence=0.5, evidence="Equation (1): first"),
            Finding(type="math_error", severity="low", confidence=0.4, evidence="Equation (1): second"),
        ], raw_output='[{"verdict":"error"}]')


def state(extension=None):
    paper = ParsedPaper(id="demo", equation_meta=[EquationInfo(
        index=0, number="1", latex="a + b = c", source="tex")])
    return WorkflowState(paper, Backend(), io.StringIO(), io.StringIO(),
        figures=0, references=0, reviewer_model=None, adapter=Adapter(), extensions=extension)


def successful_record(checker_model, verdict="confirmed"):
    return {"finding_index": 0, "verdict": verdict, "reason": "test", "debated": True,
            "checker_model": checker_model, "verifier_model": "qwen3:14b",
            "same_model": checker_model == "qwen3:14b"}


async def fake_verify(**kwargs):
    # All three models must be allowed, including PDF equation-copy vision.
    for model in (kwargs["checker_model"], "qwen3:14b", "qwen2.5vl:7b"):
        await kwargs["client"].call_model(model, [{"role": "user", "content": "verify"}])
    assert kwargs["enabled"] is True
    assert len(kwargs["result"].findings) == 1
    return [successful_record(kwargs["checker_model"])]


def test_flags_off_leave_original_workflow_without_extra_calls():
    s = state()
    result = asyncio.run(run_workflow(s))
    assert "demo_extensions" not in result
    assert len(s.pool.client.backend.models) == 1
    assert result["runtime_count"] == 1


def test_verifier_multimodel_client_remaps_indexes_and_separates_costs():
    s = state(DemoExtensions(verify=True, verifier=fake_verify))
    result = asyncio.run(run_workflow(s))
    row = result["results"][0]
    assert row["verification_status"] == "completed"
    assert [r["finding_index"] for r in row["verification"]] == [1, 2]
    assert len(row["agent_result"]["findings"]) == 3
    assert row["agent_result"] == s.results[row["task_id"]]["agent_result"]
    assert row["calls_attempted"] == 1
    assert row["verification_metrics"]["calls_attempted"] == 6
    assert result["specialist_cost_proxy_seconds"] == row["service_seconds"]
    assert result["workflow_runtime_count"] == 1
    assert result["runtime_count"] is None  # nested verifier runtimes must not be called one total
    calls = [json.loads(line) for line in s.call_log.getvalue().splitlines()]
    assert [c["call_index"] for c in calls if c["task_type"] == "verification"] == list(range(6))


def test_actual_microsoft_verifier_debates_through_pool():
    s = state(DemoExtensions(verify=True))
    result = asyncio.run(run_workflow(s))
    records = result["results"][0]["verification"]
    assert len(records) == 2
    assert all(r["debated"] and r["verdict"] == "confirmed" for r in records)
    assert result["active_slots"] == result["queued_calls"] == 0


def test_rejected_finding_kept_with_rejection_record():
    async def reject(**kwargs):
        return [successful_record(kwargs["checker_model"], "rejected")]
    result = asyncio.run(run_workflow(state(DemoExtensions(verify=True, verifier=reject))))
    assert len(result["findings"]) == 3
    assert result["findings"][1]["verification"]["verdict"] == "rejected"
    assert all(r["verdict"] == "rejected" for r in result["results"][0]["verification"])


def test_verifier_swallowed_call_failure_remains_visible():
    async def fail(**kwargs):
        return [successful_record(kwargs["checker_model"], "needs_human")]
    result = asyncio.run(run_workflow(state(DemoExtensions(verify=True, verifier=fail))))
    assert result["status"] == "incomplete"
    assert result["results"][0]["verification_status"] == "incomplete"


def test_timeout_preserves_completed_finding_and_marks_rest_unverified():
    count = 0
    async def slow(**kwargs):
        nonlocal count
        count += 1
        if count == 2:
            await asyncio.sleep(30)
        return [successful_record(kwargs["checker_model"])]
    s = state(DemoExtensions(verify=True, verifier=slow, timeout=0.03))
    result = asyncio.run(run_workflow(s))
    row = result["results"][0]
    assert row["verification_status"] == "timeout"
    assert [r["verdict"] for r in row["verification"]] == ["confirmed", "not_verified"]
    assert result["status"] == "incomplete"


def test_overall_timeout_cancels_verifier_and_keeps_evidence():
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    async def slow(**kwargs):
        entered.set()
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.set()
    async def scenario():
        s = state(DemoExtensions(verify=True, verifier=slow))
        result = await run_workflow(s, workflow_timeout=0.1)
        assert entered.is_set() and cancelled.is_set()
        assert result["status"] == "timeout"
        assert result["results"][0]["verification_status"] == "cancelled"
        assert result["active_slots"] == result["queued_calls"] == 0
    asyncio.run(scenario())


async def fake_novelty(paper, client, paper_year, cache_dir):
    assert paper_year == 2020
    for model in ("qwen3:4b-instruct", "qwen3:14b"):
        await client.call_model(model, [{"role": "user", "content": "novelty"}])
    return AgentResult(raw_output='[{"verdict":"novel","decision":"final"}]')


def test_novelty_year_routing_and_separate_metrics(tmp_path):
    s = state(DemoExtensions(novelty=True, paper_year=2020, cache_dir=tmp_path, novelty_check=fake_novelty))
    result = asyncio.run(run_workflow(s))
    assert result["results"][-1]["kind"] == "novelty"
    assert result["results"][-1]["status"] == "completed"
    assert result["demo_extensions"]["metrics"]["novelty"]["calls_attempted"] == 2
    assert result["specialist_cost_proxy_seconds"] == result["results"][0]["service_seconds"]


@pytest.mark.parametrize("raw", ['[]', '[{"verdict":"unchecked","decision":"final"}]',
                                  '[{"verdict":"novel","decision":"human"}]'])
def test_empty_unchecked_or_human_novelty_is_not_complete(tmp_path, raw):
    async def novelty(*args):
        return AgentResult(raw_output=raw)
    s = state(DemoExtensions(novelty=True, paper_year=2020, cache_dir=tmp_path, novelty_check=novelty))
    result = asyncio.run(run_workflow(s))
    assert result["status"] == "incomplete"
    assert result["results"][-1]["status"] == "incomplete"


def test_novelty_requires_explicit_year(tmp_path):
    with pytest.raises(ValueError, match="paper-year"):
        DemoExtensions(novelty=True, cache_dir=tmp_path)


def test_embedding_uses_configured_url_pool_and_unknown_token_logging(tmp_path, monkeypatch):
    import httpx
    seen = []
    s = state(DemoExtensions(novelty=True, paper_year=2020, cache_dir=tmp_path, url="http://test:11500"))
    class HTTP:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def post(self, url, json):
            assert s.pool.active_counts[EMBED_MODEL] == 1
            seen.append((url, json))
            return httpx.Response(200, json={"embeddings": [[1, 2]]}, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "AsyncClient", HTTP)
    async def scenario():
        client = MultiModelClient(s, "novelty", "embedding", [EMBED_MODEL])
        response = await client.call_model(EMBED_MODEL, [{"role": "user", "content":
            json.dumps({"texts": ["hello"], "kind": "query"})}])
        assert json.loads(response.text) == [[1, 2]]
        assert client.calls[0]["tokens_in"] is None
        assert s.pool.active_total == 0
    asyncio.run(scenario())
    assert seen == [("http://test:11500/api/embed", {"model": EMBED_MODEL, "input": ["search_query: hello"]})]


def ipc_worker(connection, paper_json, paper_year, cache_dir):
    from src.orchestrator.demo_extensions import _WorkerClient
    client = _WorkerClient(connection)
    asyncio.run(client.call_model("qwen3:4b-instruct", [{"role":"user","content":"test"}]))
    assert client.embed(["test"], "query") == [[1, 2]]
    connection.send({"op":"done", "result": AgentResult(raw_output="[]").model_dump()})
    connection.close()


def test_novelty_child_proxies_chat_and_embedding_without_direct_gpu_access(tmp_path, monkeypatch):
    import src.orchestrator.demo_extensions as module
    monkeypatch.setattr(module, "_novelty_worker", ipc_worker)
    class Client:
        def __init__(self): self.models = []
        async def call_model(self, model, messages, images=None):
            self.models.append(model)
            return ModelResponse(text='[[1,2]]', model_name=model, latency=0)
    client = Client()
    result = asyncio.run(novelty_isolated(ParsedPaper(id="x"), client, 2020, tmp_path))
    assert result.raw_output == "[]"
    assert client.models == ["qwen3:4b-instruct", EMBED_MODEL]


def sleeping_worker(connection, paper_json, paper_year, cache_dir):
    import time
    time.sleep(30)


def test_novelty_timeout_kills_worker(tmp_path, monkeypatch):
    import src.orchestrator.demo_extensions as module
    monkeypatch.setattr(module, "_novelty_worker", sleeping_worker)
    before = {p.pid for p in multiprocessing.active_children()}
    async def scenario():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(novelty_isolated(ParsedPaper(id="x"), None, 2020, tmp_path), 0.05)
    asyncio.run(scenario())
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_cli_dry_run_flags_and_pdf_guard(tmp_path):
    paper = tmp_path / "paper.json"
    paper.write_text(ParsedPaper(id="x", references=["one"]).model_dump_json())
    output = tmp_path / "output"
    cmd = [sys.executable, "-m", "src.orchestrator.run_paper_workflow", "--paper", str(paper),
           "--output", str(output), "--verify", "--novelty", "--paper-year", "2020", "--dry-run"]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    manifest = json.loads(result.stdout)
    assert manifest["novelty_enabled"] and manifest["verification_enabled"]
    assert EMBED_MODEL in manifest["additional_models"]
    assert not output.exists()
    rejected = subprocess.run(cmd + ["--pdf", str(tmp_path / "unknown.pdf")], capture_output=True)
    assert rejected.returncode != 0


def test_verification_and_novelty_finish_before_reviewer(tmp_path):
    s = state(DemoExtensions(verify=True, novelty=True, paper_year=2020, cache_dir=tmp_path,
                            verifier=fake_verify, novelty_check=fake_novelty))
    result = asyncio.run(run_workflow(s))
    events = [json.loads(line) for line in s.event_log.getvalue().splitlines()]
    phases = [e["recipient"] for e in events if e["event"] == "dispatch"]
    assert phases == ["math", "verification", "novelty", "reviewer"]
    assert result["status"] == "completed"
    assert result["needs_human"] is True


def test_real_novelty_adapter_in_child_with_no_claims_or_queries(tmp_path):
    class Client:
        async def call_model(self, model, messages, images=None):
            assert model == "qwen3:4b-instruct"
            return ModelResponse(text='{"claims": []}', model_name=model, latency=0)
    result = asyncio.run(novelty_isolated(ParsedPaper(id="empty"), Client(), 2020, tmp_path))
    assert json.loads(result.raw_output) == []
