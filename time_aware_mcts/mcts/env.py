"""Environment boundary for component-reward MCTS on reward-captures-time GridWorld."""

from __future__ import annotations

import random
from time_aware_mcts.mdp.types import (
    PENDING,
    Action,
    Components,
    Grid_Loc,
    State,
    accumulated_time_cost,
    clock_strictly_above,
)


def legal_actions(mdp, state: State) -> list[Action]:
    if mdp.is_done(state):
        return []
    return mdp.actions(state)


def is_terminal(mdp, state: State) -> bool:
    return mdp.is_done(state)


def manhattan(a: Grid_Loc, b: Grid_Loc) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def travel_time(mdp, state: State, steps: int, decision_time: float = 0.0) -> float:
    """Time ``steps`` moves take: the current vehicle's effect while it has fuel, then on foot,
    plus ``decision_time`` per move."""
    on_vehicle = min(steps, mdp.vehicle_steps_left(state))
    moving = -mdp.step_reward * (on_vehicle * state.effect + (steps - on_vehicle) * mdp.default_effect)
    return moving + steps * decision_time


def reachable_goal_locs(
    mdp,
    state: State,
    decision_time: float = 0.0,
    *,
    pending_delay: float = 0.0,
) -> list[Grid_Loc]:
    """Pending goals that can still be collected on time from ``state``.

    A goal is reachable when C(s) - estimated travel time is strictly above its
    deadline. ``pending_delay`` is decision time already spent on the current
    move and not yet stored in the state; it is not written back.

    Uses Manhattan distance, which never overestimates the path. Vehicles boarded on the way are not counted,
    so a goal reachable only by picking up a new vehicle is treated as out of reach.
    """
    clock = accumulated_time_cost(state) - pending_delay
    return [
        goal.loc
        for goal, status in zip(mdp.goals, state.goals)
        if status == PENDING
        and clock_strictly_above(
            clock - travel_time(mdp, state, manhattan(state.loc, goal.loc), decision_time),
            goal.threshold,
        )
    ]


def goal_targets(
    mdp,
    state: State,
    decision_time: float = 0.0,
    *,
    reachability_filter: bool = True,
    pending_delay: float = 0.0,
) -> list[tuple[Grid_Loc, float]]:
    """Pending goals worth heading for, each with its on-time reward.

    Goals that look reachable on time are the targets. When none does, every pending goal with a positive
    reward is still a target, because the estimate is pessimistic (full decision time per move, no vehicles
    on the way). A goal past its deadline pays nothing, so it is never a target.

    ``reachability_filter=False`` keeps every pending positive-reward goal (ablation). The default matches
    the historical heuristic.
    """
    if not reachability_filter:
        return [
            (goal.loc, goal.reward)
            for goal, status in zip(mdp.goals, state.goals)
            if status == PENDING and goal.reward > 0
        ]
    on_time = set(
        reachable_goal_locs(mdp, state, decision_time, pending_delay=pending_delay)
    )
    targets = [
        (goal.loc, goal.reward)
        for goal in mdp.goals
        if goal.loc in on_time and goal.reward > 0
    ]
    if targets:
        return targets
    return [
        (goal.loc, goal.reward)
        for goal, status in zip(mdp.goals, state.goals)
        if status == PENDING and goal.reward > 0
    ]


def progress_actions(mdp, state: State, actions: list[Action]) -> list[Action]:
    """Actions that leave the current cell (not a wall bump)."""
    progress = [
        action
        for action in actions
        if mdp._next_loc_after_action(state.loc, action) != state.loc
    ]
    return progress or list(actions)


def planning_actions(mdp, state: State) -> list[Action]:
    """Actions considered for MCTS expansion."""
    return progress_actions(mdp, state, legal_actions(mdp, state))


def sample_step(
    mdp,
    state: State,
    action: Action,
    rng: random.Random | None = None,
    decision_time: float = 0.0,
    forgive_pause: float = 0.0,
) -> tuple[State, Components, bool]:
    return mdp.sample_transition(
        state, action, rng=rng, decision_time=decision_time, forgive_pause=forgive_pause
    )

