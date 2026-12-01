"""Time left before each goal deadline."""

from __future__ import annotations

from time_aware_mcts.mdp.grid_world import GridWorld
from time_aware_mcts.mdp.types import State, accumulated_time_cost


def goal_time_left(mdp: GridWorld, idx: int, state: State, live_decision_time: float = 0.0) -> float:
    """Time left before goal ``idx`` expires; <= 0 means it is (about to be) missed.

    The clock is C(state). ``live_decision_time`` is only a display preview.
    """
    return accumulated_time_cost(state) - live_decision_time - mdp.goals[idx].threshold
