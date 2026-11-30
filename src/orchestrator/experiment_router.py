# Filename: src/orchestrator/experiment_router.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Implement the five routing policies for ECE 511 experiments.

import math
from uuid import uuid4


MODEL_PAIRS = {
    "math": ("deepseek-r1:7b", "qwen3:14b"),
    "vision": ("gemma3:4b", "qwen2.5vl:7b"),
}

POLICIES = (
    "always-small",
    "always-large",
    "round-robin",
    "performance-aware",
    "cost-aware",
)


def nonnegative(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


class ExperimentRouter:
    """One instance per experimental run, used within one event loop.

    Predictions:
      finish_seconds: predicted task completion delay, including queueing.
      cost_seconds: predicted sum of model-call service seconds per task.

    Cost is a compute-cost proxy, not money or measured GPU time.
    Budget reservations use predictions; actual usage can exceed predictions.
    """

    def __init__(self, policy, latency_target=None, budget=None):
        if policy not in POLICIES:
            raise ValueError(f"Unknown routing policy: {policy}")

        self.policy = policy
        self.latency_target = (
            None if latency_target is None
            else nonnegative(latency_target, "latency_target")
        )
        self.budget = (
            None if budget is None
            else nonnegative(budget, "budget")
        )

        if policy == "performance-aware" and self.latency_target is None:
            raise ValueError("Performance-aware routing needs a latency target.")
        if policy == "cost-aware" and self.budget is None:
            raise ValueError("Cost-aware routing needs a budget.")

        self.turns = {task_type: 0 for task_type in MODEL_PAIRS}
        self.pending = {}
        self.spent = 0.0

    @property
    def reserved(self):
        return sum(self.pending.values())

    def choose(
        self,
        task_type,
        *,
        finish_seconds=None,
        cost_seconds=None,
        remaining_min_cost=0.0,
    ):
        """Return a decision; model=None means budget admission was rejected.

        remaining_min_cost is the predicted minimum cost of tasks not yet
        admitted, excluding this task and tasks already reserved.
        """
        if task_type not in MODEL_PAIRS:
            raise ValueError(f"Unsupported task type: {task_type}")

        small, large = MODEL_PAIRS[task_type]
        reserve = 0.0

        if self.policy == "always-small":
            model = small
        elif self.policy == "always-large":
            model = large
        elif self.policy == "round-robin":
            model = (small, large)[self.turns[task_type] % 2]
            self.turns[task_type] += 1
        elif self.policy == "performance-aware":
            if finish_seconds is None:
                raise ValueError("Finish-time predictions are required.")
            finishes = {
                model: nonnegative(finish_seconds[model], "finish prediction")
                for model in (small, large)
            }
            model = (
                large
                if finishes[large] <= self.latency_target
                else min((small, large), key=finishes.get)
            )
        else:
            if cost_seconds is None:
                raise ValueError("Cost predictions are required.")
            costs = {
                model: nonnegative(cost_seconds[model], "cost prediction")
                for model in (small, large)
            }
            floor = nonnegative(remaining_min_cost, "remaining_min_cost")
            available = self.budget - self.spent - self.reserved - floor
            cheaper = min((small, large), key=costs.get)

            if costs[large] <= available:
                model = large
            elif costs[cheaper] <= available:
                model = cheaper
            else:
                return {
                    "decision_id": uuid4().hex,
                    "policy": self.policy,
                    "task_type": task_type,
                    "model": None,
                    "status": "budget_rejected",
                    "reserved_cost_seconds": 0.0,
                }

            reserve = costs[model]

        decision_id = uuid4().hex
        self.pending[decision_id] = reserve

        return {
            "decision_id": decision_id,
            "policy": self.policy,
            "task_type": task_type,
            "model": model,
            "status": "admitted",
            "reserved_cost_seconds": reserve,
        }

    def finish(self, decision_id, actual_cost_seconds):
        """Release a reservation and account for successful AND failed calls.

        Call once per admitted task, including failed/cancelled tasks.
        """
        actual = nonnegative(actual_cost_seconds, "actual_cost_seconds")
        if decision_id not in self.pending:
            raise ValueError("Unknown or already completed decision.")
        del self.pending[decision_id]
        self.spent += actual
