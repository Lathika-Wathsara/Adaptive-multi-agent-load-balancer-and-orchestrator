# File: scripts/make_tables.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Turn one experiment folder (tasks.jsonl, limits.json) into tables and plots.
#
# Usage: python3 scripts/make_tables.py /data/results/experiments/<name>

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.metrics import summarize  # noqa: E402

LARGE_MODELS = ("qwen3:14b", "qwen2.5vl:7b")
SHOWN = [("mean_latency_s", "Mean task latency (s)"), ("p95_latency_s", "95th percentile (s)"),
         ("tasks_per_min", "Tasks per minute"), ("model_seconds", "Cost (model-call s)"),
         ("target_miss_pct", "Latency-target misses (%)"), ("large_share_pct", "Stronger model (%)"),
         ("budget_used_pct", "Budget used (%)"), ("failed_pct", "Failed tasks (%)")]


def markdown(table):
    lines = []
    for load in sorted({e["load"] for e in table}):
        lines += [f"\n### Load: {load} paper(s)\n",
                  "| Router | " + " | ".join(label for _, label in SHOWN) + " |",
                  "|---" * (len(SHOWN) + 1) + "|"]
        for e in (e for e in table if e["load"] == load):
            lines.append(f"| {e['router']} | " + " | ".join(f"{e[k]:.1f}" for k, _ in SHOWN) + " |")
    return "\n".join(lines) + "\n"


def plot(table, key, label, path):
    loads = sorted({e["load"] for e in table})
    fig, axes = plt.subplots(1, len(loads), figsize=(5 * len(loads), 3.8), squeeze=False)
    for axis, load in zip(axes[0], loads):
        mine = [e for e in table if e["load"] == load]
        axis.bar([e["router"] for e in mine], [e[key] for e in mine], color="#4e79a7")
        axis.set_title(f"{load} paper(s)")
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = [json.loads(line) for line in (folder / "tasks.jsonl").read_text().splitlines()]
    limits = json.loads((folder / "limits.json").read_text())
    table = summarize(rows, limits, LARGE_MODELS)
    with (folder / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    text = markdown(table)
    (folder / "summary.md").write_text(text)
    for key, label in SHOWN[:5]:
        plot(table, key, label, folder / f"{key}.png")
    print(text)


if __name__ == "__main__":
    main()
