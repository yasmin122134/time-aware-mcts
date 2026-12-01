"""Shared types for grid-world MDP where reward captures time with human dodeling penalty."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

# Near-ties with a deadline count as exact. An arrival on the deadline is late.
TIME_ATOL = 1e-8

# ---------------------------------------------------------------------------
# Core MDP types
# ---------------------------------------------------------------------------

Action = str  # "up" | "down" | "left" | "right"
Grid_Loc = tuple[int, int]

@dataclass(frozen=True)
class Goal:
    loc: Grid_Loc
    threshold: float  # deadline, a negative time cost: C(s) <= threshold means the deadline has passed
    reward: float  # paid at the end only if collected on time; late and missed goals pay nothing

@dataclass(frozen=True)
class SpecialCell:
    """A vehicle: stepping on it sets the step-cost multiplier to `effect` until its fuel runs out."""
    loc: Grid_Loc
    effect: float  # in (0, 1): scales the negative step reward, making steps cheaper
    fuel: float  # fuel the vehicle starts with


# Per-goal status stored in State.goals
PENDING = 0
ON_TIME = 1
LATE = -1
MISSED = -2  # deadline passed before it was collected; pays nothing. Collecting it later marks it LATE, which also pays nothing.


class State(NamedTuple):
    """Environment state s = (g, z, sigma, e, f, R_step, R_idling).

    ``R_step`` and ``R_idling`` are the accumulated movement and human
    decision-time rewards. Both start at 0 and stay non-positive. Their sum is
    the only clock. Goal payoffs are not stored here.
    """

    loc: Grid_Loc
    active_special: tuple[Grid_Loc, ...]  # special cells that can still be stepped on
    goals: tuple[int, ...]  # one status per goal: PENDING / ON_TIME / LATE / MISSED; terminal when none PENDING
    effect: float  # multiplier on step cost: the current vehicle's effect, or default_effect
    fuel: float  # remaining fuel; math.inf means no vehicle is in use
    R_step: float = 0.0
    R_idling: float = 0.0


def accumulated_time_cost(state: State) -> float:
    """C(s) = R_step + R_idling. The accumulated time cost, and the only clock."""
    return state.R_step + state.R_idling


def elapsed_time(state: State) -> float:
    """Time already spent: the negation of the accumulated time cost."""
    return -accumulated_time_cost(state)


def remaining_time(state: State, deadline: float) -> float:
    """Time left before ``deadline``. Positive while the deadline is still ahead."""
    return accumulated_time_cost(state) - deadline


def clock_strictly_above(clock: float, deadline: float) -> bool:
    """True when ``clock`` is strictly greater than ``deadline``.

    A difference within ``TIME_ATOL`` counts as equality, so landing on a
    deadline up to floating-point error is not on time.
    """
    if math.isclose(clock, deadline, rel_tol=0.0, abs_tol=TIME_ATOL):
        return False
    return clock > deadline

# Decomposed rewards: "step", "dodeling" (human decision delay), and "goal"
Components = dict[str, float]
COMPONENTS: tuple[str, ...] = ("step", "dodeling", "goal")
COMPONENT_MEANING: dict[str, str] = {
    "step": "movement cost scaled by special cell effect",
    "dodeling": "time cost for human decision delay (-1.0 per second)",
    "goal": "reward of each goal collected on time, paid on the step that collects it",
}

MOVES: dict[Action, tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}
