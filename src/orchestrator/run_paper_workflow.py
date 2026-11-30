# Filename: src/orchestrator/run_paper_workflow.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Run or preview one coordinated Microsoft AutoGen paper review.

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess

from src.ingest.models import ParsedPaper, from_json
from src.orchestrator.experiment_router import POLICIES
from src.orchestrator.experiment_runner import positive
from src.orchestrator.paper_workflow import WorkflowState, run_workflow
from src.serving.client import LLMClient


async def run(args):
    text = args.paper.read_text(encoding="utf-8")
    paper = from_json(ParsedPaper, text)
    calibration = json.loads(args.calibration.read_text()) if args.calibration else None
    options = dict(policy=args.router, calibration=calibration,
                   latency_target=args.latency_target, budget=args.budget,
                   equations=args.equations, figures=args.figures, references=args.references,
                   reviewer_model=None if args.structured_only else args.reviewer_model,
                   task_timeout=args.timeout, image_root=args.image_root)
    # Construction validates the plan/calibration without network/model requests.
    state = WorkflowState(paper, None, None, None, **options)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    manifest = {
        "framework": "Microsoft AutoGen Core", "run_id": state.run_id,
        "paper": str(args.paper), "paper_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "git_commit": revision, "plan": state.plan,
        **{k: str(v) if isinstance(v, Path) else v for k, v in options.items()},
        "workflow_timeout": args.workflow_timeout, "url": args.url,
        "execution_mode": "real", "per_model_limit": 1, "total_limit": 2,
        "budget_scope": "math_and_vision_only",
        "coordinator": "deterministic_task_assignment_via_autogen_messages",
    }
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with ((args.output / "calls.jsonl").open("x") as calls,
          (args.output / "events.jsonl").open("x") as events):
        from src.orchestrator.experiment_runner import LoggedBackend
        state.pool.client = LoggedBackend(LLMClient(use_mock=False, ollama_url=args.url))
        state.call_log, state.event_log = calls, events
        report = await run_workflow(state, args.workflow_timeout)
    (args.output / "review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (args.output / "tasks.jsonl").open("x") as tasks:
        for row in report["results"]:
            tasks.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "framework", "runtime_count", "elapsed_seconds",
        "specialist_cost_proxy_seconds", "active_slots", "queued_calls", "needs_human",
    )}, indent=2))
    print("Saved:", args.output)
    return 0 if report["status"] == "completed" else 2


def main():
    parser = argparse.ArgumentParser(description="Coordinated AutoGen partial paper review.")
    parser.add_argument("--paper", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--router", choices=POLICIES, default="round-robin")
    parser.add_argument("--equations", type=int, default=1)
    parser.add_argument("--figures", type=int, default=1)
    parser.add_argument("--references", type=int, default=3)
    parser.add_argument("--reviewer-model", choices=["qwen3:14b", "qwen3:4b-instruct"], default="qwen3:14b")
    parser.add_argument("--structured-only", action="store_true",
                        help="Reviewer agent consolidates deterministically without an extra model request.")
    parser.add_argument("--timeout", type=positive, default=180)
    parser.add_argument("--workflow-timeout", type=positive, default=900)
    parser.add_argument("--url", default="http://127.0.0.1:11500")
    parser.add_argument("--image-root", type=Path, default=Path("/workspace"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--latency-target", type=positive)
    parser.add_argument("--budget", type=positive)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.equations, args.figures, args.references) < 0:
        parser.error("Task counts must be nonnegative.")
    if args.router in ("performance-aware", "cost-aware") and not args.calibration:
        parser.error("Adaptive routing requires --calibration.")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
