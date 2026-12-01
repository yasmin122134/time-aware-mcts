"""Rollout policy with per-component backups (goal-biased default)."""

from __future__ import annotations

import random

from time_aware_mcts.mcts.discount import DiscountSchedule, make_discount
from time_aware_mcts.mcts.env import (
    goal_targets,
    is_terminal,
    legal_actions,
    manhattan,
    progress_actions,
    sample_step,
)
from time_aware_mcts.mdp.types import COMPONENTS, Action, Components, Grid_Loc, State


def zero_components() -> Components:
    return {name: 0.0 for name in COMPONENTS}


def add_scaled(acc: Components, comps: Components, scale: float) -> None:
    for name in COMPONENTS:
        acc[name] += scale * comps[name]


def _rollout_action_cost(
    mdp,
    state: State,
    action: Action,
    targets: list[Grid_Loc],
    *,
    vehicle_bias: bool = True,
) -> float:
    """Heuristic cost for rollout policy: distance to the nearest target goal with bonus for special cells."""
    next_loc = mdp._next_loc_after_action(state.loc, action)
    if next_loc == state.loc:
        return 10_000.0
    cost = float(min((manhattan(next_loc, t) for t in targets), default=0))
    # Prefer stepping onto active special cells to reduce future step costs.
    # ``vehicle_bias=False`` drops that preference (ablation); the default keeps it.
    if vehicle_bias and next_loc in state.active_special:
        cost -= 1.0
    return cost


def _progress_actions(mdp, state: State, actions: list[Action]) -> list[Action]:
    return progress_actions(mdp, state, actions)


def _pick_rollout_action(
    mdp,
    state: State,
    actions: list[Action],
    rng: random.Random,
    *,
    targets: list[Grid_Loc],
    goal_bias: bool,
    epsilon: float,
    vehicle_bias: bool = True,
) -> Action:
    actions = _progress_actions(mdp, state, actions)
    if not goal_bias or rng.random() < epsilon:
        return rng.choice(actions)
    return min(
        actions,
        key=lambda a: _rollout_action_cost(mdp, state, a, targets, vehicle_bias=vehicle_bias),
    )


def goal_biased_rollout_components(
    mdp,
    state: State,
    *,
    gamma: float | None = None,
    discount: DiscountSchedule | None = None,
    max_steps: int,
    rng: random.Random,
    epsilon: float = 0.15,
    decision_time: float = 0.0,
    imagine_pauses: bool = False,
    forgive_pause: float = 0.0,
    reachability_filter: bool = True,
    vehicle_bias: bool = True,
) -> Components:
    """Walk toward the nearest goal worth collecting (see ``goal_targets``).

    The returned vector is the sum of immediate transition rewards. Movement and
    idling costs are also stored on each successor and are not added again here.
    """
    disc = discount or make_discount(gamma if gamma is not None else 0.95)
    totals = zero_components()
    discount_factor = 1.0
    s = state
    forgiven = forgive_pause
    for _ in range(max_steps):
        if is_terminal(mdp, s):
            break
        actions = legal_actions(mdp, s)
        if not actions:
            break
        if imagine_pauses:
            forgiven += decision_time
        candidates = goal_targets(
            mdp, s, decision_time, reachability_filter=reachability_filter
        )
        targets = [loc for loc, _gain in candidates]
        action = _pick_rollout_action(
            mdp,
            s,
            actions,
            rng,
            targets=targets,
            goal_bias=True,
            epsilon=epsilon,
            vehicle_bias=vehicle_bias,
        )
        step_gamma = disc.at(s)
        s, comps, done = sample_step(
            mdp, s, action, rng=rng, decision_time=decision_time, forgive_pause=forgiven
        )
        add_scaled(totals, comps, discount_factor)
        discount_factor *= step_gamma
        if done:
            break
    return totals
