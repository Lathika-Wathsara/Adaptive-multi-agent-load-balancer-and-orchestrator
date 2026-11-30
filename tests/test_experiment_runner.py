# Filename: tests/test_experiment_runner.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Check Microsoft AutoGen execution, assessment handling, and failed-call logging.

import asyncio
import io
import json

import pytest

from src.common.schemas import AgentResult
from src.orchestrator.experiment_runner import (
    LoggedBackend,
    LoggedTaskClient,
    assessment_status,
    run_autogen,
)
from src.serving.pool import ModelPool


def test_autogen_executes_checker_once():
    calls = []
    expected = AgentResult(raw_output='[{"verdict": "ok"}]')

    async def callback():
        calls.append(1)
        return expected

    result = asyncio.run(run_autogen(callback))
    assert result is expected
    assert calls == [1]


@pytest.mark.parametrize(
    "kind,record,expected",
    [
        ("math", {"verdict": "ok"}, "completed"),
        ("math", {"verdict": "unchecked"}, "incomplete"),
        ("vision", {"status": "skipped"}, "skipped"),
        ("vision", {"status": "unchecked"}, "incomplete"),
        (
            "vision",
            {"status": "checked", "claims": [{"read": None}]},
            "incomplete",
        ),
        (
            "vision",
            {"status": "checked", "claims": [{"read": 7}], "dropped": []},
            "completed",
        ),
    ],
)
def test_assessment_status(kind, record, expected):
    result = AgentResult(raw_output=json.dumps([record]))
    assert assessment_status(result, kind) == expected


def test_failure_logs_service_cost_and_releases_pool():
    class Backend:
        async def call_model(self, model, messages, images=None):
            raise RuntimeError("Simulated failure")

    async def scenario():
        logfile = io.StringIO()
        pool = ModelPool(
            {"test": 1},
            max_concurrent_total=1,
            client=LoggedBackend(Backend()),
        )
        client = LoggedTaskClient(pool, "test", {"task_id": "t1"}, logfile)

        with pytest.raises(RuntimeError, match="Simulated failure"):
            await client.call_model(
                "test", [{"role": "user", "content": "test"}]
            )

        row = json.loads(logfile.getvalue())
        assert row["status"] == "failed"
        assert row["service_start_time"] is not None
        assert row["service_end_time"] is not None
        assert row["service_seconds"] >= 0
        assert row["queue_seconds"] >= 0
        assert row["tokens_out"] is None
        assert pool.active_total == 0
        assert sum(pool.queue_counts.values()) == 0

    asyncio.run(scenario())


def test_autogen_timeout_cancels_checker():
    async def scenario():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def callback():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        job = asyncio.create_task(run_autogen(callback))
        await asyncio.wait_for(started.wait(), timeout=2.0)

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(job, timeout=0.05)

        assert cancelled.is_set()

    asyncio.run(scenario())