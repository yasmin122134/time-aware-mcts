"""Shared clock line for explanation notes."""

from __future__ import annotations


def budget_left(mdp, state, decision_time: float = 0.0) -> float:
    """Time left until the last pending goal deadline, after an optional live deliberation delay.

    The clock is C(state). ``decision_time`` is not written into the state.
    """
    return mdp.budget_left(state, decision_time)


def countdown_budget_line(mdp, decision_time: float | None = None) -> str:
    """Countdown to the last pending goal deadline with optional decision delay."""
    delay = decision_time or 0.0
    remaining = budget_left(mdp, mdp.current_state, delay)

    parts = [f"countdown budget: {remaining:.1f}/{mdp.horizon:.1f} remaining until the last goal deadline"]
    if delay > 0.0:
        parts.append(f"dodeling delay: {delay:.2f}s (-{delay:.2f} penalty)")
    return ", ".join(parts)


time_budget_line = countdown_budget_line
