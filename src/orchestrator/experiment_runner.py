# Filename: src/orchestrator/experiment_runner.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Run Microsoft AutoGen specialist tasks with routing policies, controlled
#          arrivals, shared serving limits, and per-call experiment logs.

import argparse
import asyncio
import contextvars
import hashlib
import json
import math
import random
import time
from pathlib import Path
from uuid import uuid4

from importlib.metadata import version
from src.orchestrator.autogen_executor import run_autogen

from src.agents.math_checker import build_steps
from src.agents.vision_checker import build_items
from src.ingest.models import ParsedPaper, from_json
from src.orchestrator.experiment_router import (
    ExperimentRouter,
    MODEL_PAIRS,
    POLICIES,
)
from src.orchestrator.real_agent_adapter import RealAgentAdapter
from src.serving.client import LLMClient
from src.serving.pool import ModelPool


ACTIVE_CALL = contextvars.ContextVar("experiment_active_call")


class LoggedBackend:
    """Runs after ModelPool has granted capacity."""

    def __init__(self, backend):
        self.backend = backend

    async def call_model(self, model, messages, images=None):
        record = ACTIVE_CALL.get()
        start = time.monotonic()
        record["service_start_time"] = time.time()
        record["queue_seconds"] = start - record["_queued_monotonic"]

        try:
            response = await self.backend.call_model(
                model=model,
                messages=messages,
                images=images,
            )
            record.update(
                response_model=response.model_name,
                model_latency_seconds=response.latency,
                tokens_in=response.tokens_in,
                tokens_out=response.tokens_out,
            )
            return response
        finally:
            record["service_end_time"] = time.time()
            record["service_seconds"] = time.monotonic() - start


class LoggedTaskClient:
    """One task's calls, including failures and queue cancellation."""

    def __init__(self, pool, model, metadata, logfile):
        self.pool = pool
        self.model = model
        self.metadata = metadata
        self.logfile = logfile
        self.calls = []

    async def call_model(self, model, messages, images=None):
        if model != self.model:
            raise ValueError("The checker attempted an unselected model.")

        record = {
            **self.metadata,
            "call_index": len(self.calls),
            "model": model,
            "enqueue_time": time.time(),
            "_queued_monotonic": time.monotonic(),
            "service_start_time": None,
            "service_end_time": None,
            "service_seconds": 0.0,
            "queue_seconds": None,
            "model_latency_seconds": None,
            "tokens_in": None,
            "tokens_out": None,
            "status": "running",
        }
        self.calls.append(record)
        token = ACTIVE_CALL.set(record)

        try:
            response = await self.pool.call_model(
                model=model,
                messages=messages,
                images=images,
            )
            record["status"] = "completed"
            return response
        except asyncio.CancelledError:
            record["status"] = "cancelled"
            raise
        except Exception as error:
            record.update(
                status="failed",
                error_type=type(error).__name__,
                error_message=str(error)[:1000],
            )
            raise
        finally:
            record["end_time"] = time.time()
            if record["queue_seconds"] is None:
                record["queue_seconds"] = (
                    time.monotonic() - record["_queued_monotonic"]
                )
            record.pop("_queued_monotonic")
            ACTIVE_CALL.reset(token)
            self.logfile.write(json.dumps(record) + "\n")
            self.logfile.flush()


def assessment_status(result, task_type):
    """Execution success is separate from mathematical correctness."""
    try:
        records = json.loads(result.raw_output)
        if (
            not isinstance(records, list)
            or len(records) != 1
            or not isinstance(records[0], dict)
        ):
            return "incomplete"

        record = records[0]
        if task_type == "math":
            return (
                "completed"
                if record.get("verdict") in ("ok", "error")
                else "incomplete"
            )

        if record.get("status") == "skipped":
            return "skipped"
        if record.get("status") != "checked":
            return "incomplete"

        # A checked item can still contain quantities the model could not read.
        if any(
            claim.get("read") is None
            for claim in record.get("claims", [])
        ):
            return "incomplete"
        if record.get("dropped"):
            return "incomplete"
        return "completed"
    except (TypeError, ValueError, AttributeError):
        return "incomplete"


def prepare_tasks(paths, equations, figures):
    papers = {}
    groups = []
    sources = []

    for path in paths:
        text = path.read_text(encoding="utf-8")
        paper = from_json(ParsedPaper, text)
        if paper.id in papers:
            raise ValueError(f"Duplicate paper ID: {paper.id}")
        papers[paper.id] = paper
        sources.append({
            "paper_id": paper.id,
            "path": str(path),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        })

        selected = []
        for step in build_steps(paper, max_equations=equations):
            selected.append(("math", str(step["number"])))
        for item in build_items(paper, max_items=figures):
            selected.append(("vision", item["id"]))

        if not selected:
            raise ValueError(f"No selected tasks for {paper.id}")

        groups.append([
            {
                "paper_id": paper.id,
                "task_type": kind,
                "item_id": item_id,
                "task_id": f"{paper.id}:{kind}:{index}:{item_id}",
            }
            for index, (kind, item_id) in enumerate(selected)
        ])

    # Interleave papers rather than placing every task of paper 1 first.
    tasks = [
        group[index]
        for index in range(max(map(len, groups)))
        for group in groups
        if index < len(group)
    ]
    return papers, tasks, sources


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number.")
    return number


async def run(args):
    papers, tasks, sources = prepare_tasks(
        args.papers, args.equations, args.figures
    )
    rng = random.Random(args.seed)
    offset = 0.0
    for index, task in enumerate(tasks):
        if args.arrival == "poisson" and index:
            offset += rng.expovariate(args.rate)
        task["arrival_offset_seconds"] = offset

    estimates = {}
    if args.calibration:
        estimates = json.loads(args.calibration.read_text())

    adaptive = args.router in ("performance-aware", "cost-aware")
    if adaptive:
        for kind in {task["task_type"] for task in tasks}:
            for model in MODEL_PAIRS[kind]:
                for field in ("task_seconds", "cost_seconds"):
                    value = estimates[kind][model][field]
                    if not math.isfinite(float(value)) or float(value) <= 0:
                        raise ValueError(f"Invalid calibration: {kind}/{model}/{field}")

    manifest = {
        "framework": "Microsoft AutoGen Core",
        "framework_version": version("autogen-core"),
        "router": args.router,
        "arrival": args.arrival,
        "rate_tasks_per_second": args.rate if args.arrival == "poisson" else None,
        "seed": args.seed,
        "repetition": args.repetition,
        "sources": sources,
        "tasks": tasks,
        "calibration": estimates,
        "latency_target": args.latency_target,
        "budget": args.budget,
        "task_timeout": args.timeout,
        "ollama_url": args.url,
        "execution_mode": "real",
        "reference_enabled": False,
        "novelty_enabled": False,
        "verifier_enabled": False,
        "per_model_limit": 1,
        "total_limit": 2,
    }

    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return

    router = ExperimentRouter(
        args.router,
        latency_target=args.latency_target,
        budget=args.budget,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    run_id = uuid4().hex
    manifest["run_id"] = run_id
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    models = {model: 1 for pair in MODEL_PAIRS.values() for model in pair}
    pool = ModelPool(
        model_limits=models,
        max_concurrent_total=2,
        client=LoggedBackend(
            LLMClient(use_mock=False, ollama_url=args.url)
        ),
    )
    adapter = RealAgentAdapter(max_equations=1, max_items=1)
    origin = time.monotonic()
    origin_wall = time.time()
    outstanding = {}
    jobs = []

    with (
        (args.output / "calls.jsonl").open("x") as call_log,
        (args.output / "tasks.jsonl").open("x") as task_log,
    ):
        async def execute_one(task, decision):
            metadata = {
                "run_id": run_id,
                "router": args.router,
                "arrival": args.arrival,
                "repetition": args.repetition,
                "paper_count": len(papers),
                **task,
                "task_arrival_time": (
                    origin_wall + task["arrival_offset_seconds"]
                ),
                "execution_mode": "real",
            }
            row = {**metadata, "decision": decision}
            client = None
            started = time.monotonic()

            try:
                if decision["model"] is None:
                    row["status"] = "budget_rejected"
                else:
                    client = LoggedTaskClient(
                        pool, decision["model"], metadata, call_log
                    )
                    kind = task["task_type"]
                    options = (
                        {"numbers": [task["item_id"]]}
                        if kind == "math"
                        else {"ids": [task["item_id"]]}
                    )

                    async def invoke():
                        return await adapter.execute(
                            paper=papers[task["paper_id"]],
                            agent=(
                                "math_checker" if kind == "math"
                                else "figure_checker"
                            ),
                            model=decision["model"],
                            client=client,
                            image_root=args.image_root,
                            **options,
                        )

                    result = await asyncio.wait_for(
                        run_autogen(invoke), timeout=args.timeout
                    )
                    row["agent_result"] = result.model_dump()
                    row["status"] = assessment_status(result, kind)

                    if any(c["status"] != "completed" for c in client.calls):
                        row["status"] = "incomplete"

            except asyncio.TimeoutError:
                row.update(status="timeout", error_type="TimeoutError")
            except asyncio.CancelledError:
                row["status"] = "cancelled"
                raise
            except Exception as error:
                row.update(
                    status="failed",
                    error_type=type(error).__name__,
                    error_message=str(error)[:1000],
                )
            finally:
                calls = client.calls if client else []
                service = sum(c["service_seconds"] for c in calls)
                queue = sum(c["queue_seconds"] for c in calls)
                finished = time.monotonic()
                elapsed = finished - started

                row.update(
                    end_time=time.time(),
                    task_latency_seconds=(
                        finished - origin - task["arrival_offset_seconds"]
                    ),
                    execution_seconds=elapsed,
                    service_seconds=service,
                    queue_seconds=queue,
                    task_seconds_excluding_call_queues=max(0.0, elapsed - queue),
                    calls_attempted=len(calls),
                    calls_completed=sum(c["status"] == "completed" for c in calls),
                    needs_human=True,
                )
                if decision["model"] is not None:
                    router.finish(decision["decision_id"], service)
                outstanding.pop(task["task_id"], None)
                task_log.write(json.dumps(row, ensure_ascii=False) + "\n")
                task_log.flush()
            return row

        try:
            for index, task in enumerate(tasks):
                delay = origin + task["arrival_offset_seconds"] - time.monotonic()
                await asyncio.sleep(max(0.0, delay))
                kind = task["task_type"]
                choices = MODEL_PAIRS[kind]
                kwargs = {}

                if adaptive:
                    now = time.monotonic()
                    remaining = [
                        (entry["model"], max(0.0, entry["finish"] - now))
                        for entry in outstanding.values()
                    ]
                    global_wait = sum(value for _, value in remaining) / 2
                    finish = {
                        model: max(
                            sum(value for name, value in remaining if name == model),
                            global_wait,
                        ) + estimates[kind][model]["task_seconds"]
                        for model in choices
                    }
                    kwargs["finish_seconds"] = finish
                    kwargs["cost_seconds"] = {
                        model: estimates[kind][model]["cost_seconds"]
                        for model in choices
                    }
                    kwargs["remaining_min_cost"] = sum(
                        min(
                            estimates[later["task_type"]][model]["cost_seconds"]
                            for model in MODEL_PAIRS[later["task_type"]]
                        )
                        for later in tasks[index + 1:]
                    )

                decision = router.choose(kind, **kwargs)
                if adaptive and decision["model"] is not None:
                    outstanding[task["task_id"]] = {
                        "model": decision["model"],
                        "finish": time.monotonic() + kwargs["finish_seconds"][decision["model"]],
                    }
                jobs.append(asyncio.create_task(execute_one(task, decision)))

            results = await asyncio.gather(*jobs)
        except BaseException:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            raise

    summary = {
        "run_id": run_id,
        "router": args.router,
        "tasks_total": len(results),
        "tasks_completed": sum(r["status"] == "completed" for r in results),
        "elapsed_seconds": time.monotonic() - origin,
        "cost_proxy_seconds": router.spent,
        "active_slots": pool.active_total,
        "queued_calls": sum(pool.queue_counts.values()),
        "budget_overshoot_seconds": (
            max(0.0, router.spent - args.budget)
            if args.budget is not None else None
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("Saved:", args.output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--papers", nargs="+", type=Path, required=True)
    parser.add_argument("--router", choices=POLICIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arrival", choices=["burst", "poisson"], default="burst")
    parser.add_argument("--rate", type=positive, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--equations", type=int, default=3)
    parser.add_argument("--figures", type=int, default=2)
    parser.add_argument("--timeout", type=positive, default=180)
    parser.add_argument("--url", default="http://127.0.0.1:11500")
    parser.add_argument("--image-root", type=Path, default=Path("/workspace"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--latency-target", type=positive)
    parser.add_argument("--budget", type=positive)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.equations < 0 or args.figures < 0:
        parser.error("Task counts must be nonnegative.")
    if args.equations + args.figures == 0:
        parser.error("Select at least one task.")
    if args.router in ("performance-aware", "cost-aware") and not args.calibration:
        parser.error("This router requires --calibration.")
    if args.router == "performance-aware" and args.latency_target is None:
        parser.error("Performance-aware routing requires --latency-target.")
    if args.router == "cost-aware" and args.budget is None:
        parser.error("Cost-aware routing requires --budget.")

    asyncio.run(run(args))


if __name__ == "__main__":
    main()