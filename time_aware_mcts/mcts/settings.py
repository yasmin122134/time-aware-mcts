"""MCTS improvement toggles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MCTSSettings:
    """Goal-biased rollout. The recommended action is the most-visited root child."""

    goal_rollout_epsilon: float = 0.15
    expected_decision_time: float = 0.0  # decision time charged on every simulated move
    root_decision_time: float | None = None  # if set, the first move uses this instead (time already spent idling)
    c_puct: float = 1.4
    shuffle_expand: bool = True
    # Ablation switches. Defaults reproduce the full planner; evaluation turns them off one at a time.
    reachability_filter: bool = True
    vehicle_rollout_bias: bool = True
    optimistic_fallback: bool = True

    @classmethod
    def default(cls) -> MCTSSettings:
        return cls()


def settings_from_planner(
    planner: dict[str, Any],
    *,
    root_decision_time: float | None = None,
) -> MCTSSettings:
    """Build search settings from a ``planner_dict`` (or experiment override) mapping.

    All algorithmic fields come from ``planner``. ``root_decision_time`` is the only
    runtime overlay (idling already spent on the current move).
    """
    return MCTSSettings(
        goal_rollout_epsilon=float(planner.get("goal_rollout_epsilon", 0.15)),
        expected_decision_time=float(planner["expected_decision_time"]),
        root_decision_time=root_decision_time,
        c_puct=float(planner["c_puct"]),
        shuffle_expand=bool(planner.get("shuffle_expand", True)),
        reachability_filter=bool(planner.get("reachability_filter", True)),
        vehicle_rollout_bias=bool(planner.get("vehicle_rollout_bias", True)),
        optimistic_fallback=bool(planner.get("optimistic_fallback", True)),
    )
