# Filename: tests/test_experiment_router.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Verify routing choices and concurrent-task budget reservations.

import pytest

from src.orchestrator.experiment_router import ExperimentRouter, MODEL_PAIRS


@pytest.mark.parametrize("task_type", ["math", "vision"])
def test_fixed_policies(task_type):
    small, large = MODEL_PAIRS[task_type]
    assert ExperimentRouter("always-small").choose(task_type)["model"] == small
    assert ExperimentRouter("always-large").choose(task_type)["model"] == large


def test_round_robin_has_independent_agent_counters():
    router = ExperimentRouter("round-robin")
    assert router.choose("math")["model"] == MODEL_PAIRS["math"][0]
    assert router.choose("vision")["model"] == MODEL_PAIRS["vision"][0]
    assert router.choose("math")["model"] == MODEL_PAIRS["math"][1]
    assert router.choose("math")["model"] == MODEL_PAIRS["math"][0]


def test_performance_target():
    small, large = MODEL_PAIRS["math"]
    router = ExperimentRouter("performance-aware", latency_target=15)

    assert router.choose(
        "math", finish_seconds={small: 5, large: 12}
    )["model"] == large

    assert router.choose(
        "math", finish_seconds={small: 8, large: 20}
    )["model"] == small

    # Both miss the deadline: choose the earlier expected completion.
    assert router.choose(
        "math", finish_seconds={small: 30, large: 20}
    )["model"] == large


def test_budget_reserves_for_inflight_and_remaining_tasks():
    small, large = MODEL_PAIRS["math"]
    costs = {small: 3, large: 8}
    router = ExperimentRouter("cost-aware", budget=14)

    first = router.choose(
        "math", cost_seconds=costs, remaining_min_cost=6
    )
    assert first["model"] == large

    second = router.choose(
        "math", cost_seconds=costs, remaining_min_cost=3
    )
    assert second["model"] == small
    assert router.reserved == 11

    third = router.choose("math", cost_seconds=costs)
    assert third["model"] == small
    assert router.reserved == 14

    rejected = router.choose("math", cost_seconds=costs)
    assert rejected["status"] == "budget_rejected"

    router.finish(first["decision_id"], actual_cost_seconds=10)
    assert router.spent == 10
    assert router.reserved == 6

    with pytest.raises(ValueError, match="already completed"):
        router.finish(first["decision_id"], actual_cost_seconds=10)


def test_cost_policy_uses_measured_cheaper_option():
    small, large = MODEL_PAIRS["vision"]
    router = ExperimentRouter("cost-aware", budget=5)
    result = router.choose(
        "vision", cost_seconds={small: 8, large: 4}
    )
    assert result["model"] == large


def test_missing_configuration_is_rejected():
    with pytest.raises(ValueError):
        ExperimentRouter("performance-aware")
    with pytest.raises(ValueError):
        ExperimentRouter("cost-aware")
