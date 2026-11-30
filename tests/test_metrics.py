# File: tests/test_metrics.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Tests for src/eval/metrics.py on hand-made task rows.

from src.eval.metrics import percentile, summarize


def row(end, model="big", copy=0, run=1, status="completed"):
    return {"load": 1, "router": "r", "run": run, "end": end, "model": model, "paper_copy": copy,
            "busy_seconds": 5.0, "tokens_in": 10, "tokens_out": 20, "status": status}


def test_percentile():
    assert percentile([3, 1, 2, 4], 0.5) == 2
    assert percentile(list(range(1, 21)), 0.95) == 19


def test_metrics_by_hand():
    rows = [row(10), row(30, "small", status="failed"), row(20, copy=1), row(60, copy=1)]
    limits = {"1": {"latency_target": 25, "cost_budget": 40}}
    [entry] = summarize(rows, limits, ("big",))
    assert entry["mean_latency_s"] == 30 and entry["total_time_s"] == 60
    assert entry["tasks_per_min"] == 4 and entry["papers_per_min"] == 2
    assert entry["mean_paper_latency_s"] == 45
    assert entry["model_seconds"] == 20 and entry["budget_used_pct"] == 50
    assert entry["target_miss_pct"] == 50 and entry["large_share_pct"] == 75
    assert entry["failed_pct"] == 25 and entry["tokens"] == 120


def test_runs_are_averaged():
    rows = [row(10, run=1), row(30, run=2)]
    [entry] = summarize(rows, {"1": {"latency_target": 20, "cost_budget": 10}}, ("big",))
    assert entry["runs"] == 2 and entry["mean_latency_s"] == 20 and entry["target_miss_pct"] == 50
