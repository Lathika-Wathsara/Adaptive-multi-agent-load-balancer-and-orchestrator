# File: tests/test_matrix_tables.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Tests for the experiment runner tables.

import json

from scripts.matrix_tables import combine, markdown, read_run


def make_run(root, name, total):
    folder = root / name
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(
        {"router": "cost-aware", "arrival": "burst", "sources": [{}],
         "latency_target": 15, "budget": 40}))
    (folder / "summary.json").write_text(json.dumps(
        {"tasks_total": 2, "elapsed_seconds": total, "cost_proxy_seconds": 30}))
    rows = [{"status": "completed", "task_latency_seconds": 10,
             "decision": {"model": "qwen3:14b"}},
            {"status": "timeout", "task_latency_seconds": 20,
             "decision": {"model": "gemma3:4b"}}]
    (folder / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def test_run_numbers_and_repetitions(tmp_path):
    runs = [read_run(make_run(tmp_path, f"burst_1paper__cost-aware__rep{n}", total))
            for n, total in ((1, 20), (2, 40))]
    first = runs[0]
    assert first["workload"] == "burst_1paper"
    assert first["mean_latency_s"] == 15 and first["tasks_per_min"] == 6
    assert first["failed_pct"] == 50 and first["large_share_pct"] == 50
    assert first["target_miss_pct"] == 50 and first["budget_used_pct"] == 75
    entry = combine(runs)[0]
    assert entry["runs"] == 2 and entry["total_time_s"] == 30
    assert (entry["total_time_s_min"], entry["total_time_s_max"]) == (20, 40)
    assert "30.0 (20.0-40.0)" in markdown([entry])
