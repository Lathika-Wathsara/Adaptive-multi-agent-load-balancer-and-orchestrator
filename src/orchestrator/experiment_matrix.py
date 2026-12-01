# Filename: src/orchestrator/experiment_matrix.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Preview or execute reproducible routing experiment matrices.

import argparse
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

from src.orchestrator.experiment_router import MODEL_PAIRS, POLICIES
from src.orchestrator.experiment_runner import prepare_tasks


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite value.")
    return number


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--papers", nargs="+", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--low-rate", type=positive, default=0.02)
    parser.add_argument("--high-rate", type=positive, default=0.2)
    parser.add_argument("--latency-target", type=positive, default=30)
    parser.add_argument("--budget-per-paper", type=positive, default=83)
    parser.add_argument("--timeout", type=positive, default=180)
    parser.add_argument("--url", default="http://127.0.0.1:11500")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--burst-only",
        action="store_true",
        help="Run only the burst workloads.",
    )
    args = parser.parse_args()

    if len(args.papers) not in (1, 4):
        parser.error("Supply either one or four distinct usable papers.")
    if args.repetitions < 1:
        parser.error("Repetitions must be positive.")
    if args.low_rate >= args.high_rate:
        parser.error("Low arrival rate must be smaller than high arrival rate.")
    if args.output.exists():
        parser.error("Use a new output directory; existing runs are preserved.")

    calibration = json.loads(args.calibration.read_text())
    for kind, models in MODEL_PAIRS.items():
        for model in models:
            for field in ("task_seconds", "cost_seconds"):
                value = float(calibration[kind][model][field])
                if not math.isfinite(value) or value <= 0:
                    parser.error(f"Invalid calibration: {kind}/{model}/{field}")

    workloads = [
        ("burst_1paper", args.papers[:1], "burst", None),
    ]
    if len(args.papers) == 4:
        workloads.append(("burst_4papers", args.papers, "burst", None))
    if not args.burst_only:
        workloads.extend([
            ("arrival_low", args.papers, "poisson", args.low_rate),
            ("arrival_high", args.papers, "poisson", args.high_rate),
        ])

    workload_info = []
    for name, paths, arrival, rate in workloads:
        _, tasks, sources = prepare_tasks(paths, equations=3, figures=2)
        workload_info.append({
            "name": name,
            "arrival": arrival,
            "rate_tasks_per_second": rate,
            "paper_count": len(paths),
            "task_count": len(tasks),
            "sources": sources,
            "tasks": tasks,
        })

    jobs = []
    for repetition in range(1, args.repetitions + 1):
        shift = (repetition - 1) % len(POLICIES)
        order = POLICIES[shift:] + POLICIES[:shift]

        for name, paths, arrival, rate in workloads:
            for policy in order:
                destination = (
                    args.output / f"{name}__{policy}__rep{repetition}"
                )
                command = [
                    sys.executable,
                    "-m", "src.orchestrator.experiment_runner",
                    "--papers", *map(str, paths),
                    "--router", policy,
                    "--output", str(destination),
                    "--arrival", arrival,
                    "--equations", "3",
                    "--figures", "2",
                    "--seed", str(repetition),
                    "--repetition", str(repetition),
                    "--calibration", str(args.calibration),
                    "--latency-target", str(args.latency_target),
                    "--budget", str(args.budget_per_paper * len(paths)),
                    "--timeout", str(args.timeout),
                    "--url", args.url,
                ]
                if rate is not None:
                    command.extend(["--rate", str(rate)])
                jobs.append({
                    "workload": name,
                    "policy": policy,
                    "repetition": repetition,
                    "output": str(destination),
                    "command": command,
                })

    print("Planned runs:", len(jobs))
    for workload in workload_info:
        print(
            workload["name"],
            f"papers={workload['paper_count']}",
            f"tasks={workload['task_count']}",
        )

    if not args.execute:
        print("\nPREVIEW ONLY — no GPU calls or output files.")
        for job in jobs:
            print(shlex.join(job["command"]))
        return

    args.output.mkdir(parents=True, exist_ok=False)
    plan = {
        "framework": "Microsoft AutoGen Core",
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "papers"
        },
        "calibration_snapshot": calibration,
        "workloads": workload_info,
        "jobs": jobs,
    }
    (args.output / "matrix_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n"
    )

    with (args.output / "matrix_progress.jsonl").open("x") as progress:
        for index, job in enumerate(jobs, start=1):
            # Refuse a changing calibration partway through the matrix.
            if json.loads(args.calibration.read_text()) != calibration:
                raise SystemExit("Calibration changed; matrix stopped.")

            # Check source JSON content before each run.
            _, _, current_sources = prepare_tasks(
                [Path(p) for p in next(
                    item["sources"]
                    for item in workload_info
                    if item["name"] == job["workload"]
                ) for p in [p["path"]]],
                equations=3,
                figures=2,
            )
            expected = next(
                item["sources"]
                for item in workload_info
                if item["name"] == job["workload"]
            )
            if current_sources != expected:
                raise SystemExit("Paper inputs changed; matrix stopped.")

            print(
                f"\n[{index}/{len(jobs)}] "
                f"{job['workload']} {job['policy']} "
                f"rep={job['repetition']}",
                flush=True,
            )
            completed = subprocess.run(job["command"])
            record = {
                **{k: v for k, v in job.items() if k != "command"},
                "returncode": completed.returncode,
            }
            progress.write(json.dumps(record) + "\n")
            progress.flush()

            if completed.returncode != 0:
                raise SystemExit(
                    "Runner process failed. Matrix stopped; existing logs retained."
                )

    print("\nMatrix finished:", args.output)


if __name__ == "__main__":
    main()