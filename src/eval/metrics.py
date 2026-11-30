# File: src/eval/metrics.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Latency, throughput and cost per router and load, from one-row-per-task logs.

import math
import statistics


def percentile(values, share):
    """Nearest-rank percentile, e.g. share=0.95."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def run_metrics(rows, limits, large_models):
    """Metrics of one run (one router at one load, all tasks arriving at time 0).

    Each row needs: end (seconds from arrival), busy_seconds (model-call time without
    queue wait, failed calls included), tokens_in, tokens_out, status, model, paper_copy. limits: latency_target and cost_budget.
    """
    ends = [r["end"] for r in rows]
    total = max(ends)
    cost = sum(r["busy_seconds"] for r in rows)
    papers = {}
    for r in rows:
        papers[r["paper_copy"]] = max(papers.get(r["paper_copy"], 0.0), r["end"])
    return {
        "tasks": len(rows),
        "mean_latency_s": statistics.mean(ends),
        "p95_latency_s": percentile(ends, 0.95),
        "mean_paper_latency_s": statistics.mean(papers.values()),
        "total_time_s": total,
        "tasks_per_min": 60 * len(rows) / total,
        "papers_per_min": 60 * len(papers) / total,
        "model_seconds": cost,
        "tokens": sum(r["tokens_in"] + r["tokens_out"] for r in rows),
        "target_miss_pct": 100 * sum(e > limits["latency_target"] for e in ends) / len(rows),
        "budget_used_pct": 100 * cost / limits["cost_budget"],
        "large_share_pct": 100 * sum(r["model"] in large_models for r in rows) / len(rows),
        "failed_pct": 100 * sum(r["status"] == "failed" for r in rows) / len(rows),
    }


def summarize(rows, limits, large_models):
    """One entry per (load, router): each metric averaged over the runs."""
    groups = {}
    for r in rows:
        groups.setdefault((r["load"], r["router"]), {}).setdefault(r["run"], []).append(r)
    table = []
    for (load, router), runs in groups.items():
        each = [run_metrics(tasks, limits[str(load)], large_models) for tasks in runs.values()]
        entry = {"load": load, "router": router, "runs": len(each)}
        entry.update({key: statistics.mean(m[key] for m in each) for key in each[0]})
        table.append(entry)
    return sorted(table, key=lambda e: e["load"])
