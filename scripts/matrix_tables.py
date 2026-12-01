# File: scripts/matrix_tables.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Tables and plots for the experiment runner logs (manifest, tasks, summary).
#
# Usage: python3 scripts/matrix_tables.py <results folder> --out <output folder>

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.metrics import percentile  # noqa: E402

LARGE_MODELS = ("qwen3:14b", "qwen2.5vl:7b")
STATUSES = ("completed", "incomplete", "failed", "timeout", "budget_rejected", "cancelled")
SHOWN = [("total_time_s", "Total time (s)"), ("mean_latency_s", "Mean task latency (s)"),
         ("p95_latency_s", "95th percentile (s)"), ("tasks_per_min", "Tasks per minute"),
         ("cost_s", "Cost (model-call s)"), ("completed_pct", "Completed (%)"),
         ("incomplete_pct", "Incomplete (%)"), ("failed_pct", "Failed or timed out (%)"),
         ("large_share_pct", "Stronger model (%)"), ("target_miss_pct", "Latency-target misses (%)"),
         ("budget_used_pct", "Budget used (%)")]
PLOTTED = SHOWN[:5]


def read_run(folder):
    """The numbers of one finished run."""
    manifest = json.loads((folder / "manifest.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "tasks.jsonl").read_text().splitlines()]
    if len(rows) != summary["tasks_total"]:
        raise ValueError(f"{folder.name}: {len(rows)} task rows, expected {summary['tasks_total']}")
    workload = (folder.name.split("__")[0] if "__" in folder.name
                else f"{manifest['arrival']}_{len(manifest['sources'])}papers")
    latency = [r["task_latency_seconds"] for r in rows]
    total = summary["elapsed_seconds"]
    cost = summary["cost_proxy_seconds"]
    target, budget = manifest.get("latency_target"), manifest.get("budget")

    def share(condition):
        return 100 * sum(1 for r in rows if condition(r)) / len(rows)

    return {
        "workload": workload, "router": manifest["router"], "run": folder.name,
        "total_time_s": total,
        "mean_latency_s": sum(latency) / len(latency),
        "p95_latency_s": percentile(latency, 0.95),
        "tasks_per_min": 60 * len(rows) / total,
        "cost_s": cost,
        "completed_pct": share(lambda r: r["status"] == "completed"),
        "incomplete_pct": share(lambda r: r["status"] == "incomplete"),
        "failed_pct": share(lambda r: r["status"] in ("failed", "timeout", "cancelled")),
        "rejected_pct": share(lambda r: r["status"] == "budget_rejected"),
        "large_share_pct": share(lambda r: r["decision"]["model"] in LARGE_MODELS),
        "target_miss_pct": None if target is None
        else share(lambda r: r["task_latency_seconds"] > target),
        "budget_used_pct": None if budget is None else 100 * cost / budget,
    }


def combine(runs):
    """Mean, minimum and maximum over the repetitions of each workload and router."""
    groups = {}
    for run in runs:
        groups.setdefault((run["workload"], run["router"]), []).append(run)
    table = []
    for (workload, router), mine in sorted(groups.items()):
        entry = {"workload": workload, "router": router, "runs": len(mine)}
        for key, _ in SHOWN:
            values = [r[key] for r in mine if r[key] is not None]
            entry[key] = sum(values) / len(values) if values else None
            entry[key + "_min"] = min(values) if values else None
            entry[key + "_max"] = max(values) if values else None
        table.append(entry)
    return table


def cell(entry, key):
    if entry[key] is None:
        return "-"
    if entry["runs"] == 1:
        return f"{entry[key]:.1f}"
    return f"{entry[key]:.1f} ({entry[key + '_min']:.1f}-{entry[key + '_max']:.1f})"


def markdown(table):
    lines = ["Mean over repetitions, with minimum and maximum in brackets."]
    for workload in sorted({e["workload"] for e in table}):
        lines += [f"\n### Workload: {workload}\n",
                  "| Router | Runs | " + " | ".join(label for _, label in SHOWN) + " |",
                  "|---" * (len(SHOWN) + 2) + "|"]
        for e in (e for e in table if e["workload"] == workload):
            lines.append(f"| {e['router']} | {e['runs']} | "
                         + " | ".join(cell(e, key) for key, _ in SHOWN) + " |")
    return "\n".join(lines) + "\n"


def plot(table, key, label, path):
    workloads = sorted({e["workload"] for e in table})
    fig, axes = plt.subplots(1, len(workloads), figsize=(4.5 * len(workloads), 3.8),
                             squeeze=False)
    for axis, workload in zip(axes[0], workloads):
        mine = [e for e in table if e["workload"] == workload]
        values = [e[key] for e in mine]
        spread = [[e[key] - e[key + "_min"] for e in mine],
                  [e[key + "_max"] - e[key] for e in mine]]
        spread = [[max(0.0, v) for v in side] for side in spread]
        axis.bar([e["router"] for e in mine], values, yerr=spread, capsize=4, color="#4e79a7")
        axis.set_title(workload)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for manifest in sorted(args.results.rglob("manifest.json")):
        folder = manifest.parent
        if not (folder / "summary.json").exists():
            print("skipped (not finished):", folder.name)
            continue
        runs.append(read_run(folder))
    if not runs:
        raise SystemExit("no finished run found")
    table = combine(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("runs.csv", runs), ("summary.csv", table)):
        with (args.out / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = markdown(table)
    (args.out / "summary.md").write_text(text)
    for key, label in PLOTTED:
        plot(table, key, label, args.out / f"{key}.png")
    print(text)


if __name__ == "__main__":
    main()
