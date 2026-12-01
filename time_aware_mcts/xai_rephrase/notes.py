"""Organized notes for the four explanations.

These are the only facts the rewriter is allowed to use. The wording is plain
on purpose: a person can read it as-is, and a model can only rearrange it.
"""

from __future__ import annotations

from time_aware_mcts.mdp.types import Action
from time_aware_mcts.xai.contrastive import ContrastiveExplanation
from time_aware_mcts.xai.plan_next import PlanNextExplanation, PlanStep
from time_aware_mcts.xai.val_explain import ValExplanation

_PART = {
    "step": "movement",
    "dodeling": "waiting",
    "goal": "the goal payoff",
}


def _step_phrase(action: Action, count: int, *, into_goal: bool) -> str:
    if into_goal:
        return f"{action} into a goal"
    unit = "step" if count == 1 else "steps"
    return f"{action} for {count} {unit}"


def _route_bits(path: list[PlanStep]) -> list[str]:
    """Group a straight run, and name every step that lands on a goal."""
    bits: list[str] = []
    action: Action | None = None
    count = 0
    for step in path:
        if step.on_goal:
            if count and action is not None:
                bits.append(_step_phrase(action, count, into_goal=False))
                count = 0
            bits.append(_step_phrase(step.action, 1, into_goal=True))
            action = step.action
            continue
        if count and step.action != action and action is not None:
            bits.append(_step_phrase(action, count, into_goal=False))
            count = 0
        action = step.action
        count += 1
    if count and action is not None:
        bits.append(_step_phrase(action, count, into_goal=False))
    return bits


def route_sentence(
    path: list[PlanStep],
    *,
    reached: bool,
    timed_out: bool,
    speedup_only: bool = False,
) -> str:
    """One sentence for the steps after the chosen move."""
    bits = _route_bits(path)
    if not bits:
        return "No further steps stand out."
    sentence = "Then go " + ", then ".join(bits)
    if reached and speedup_only:
        sentence += ", and collect every goal only if we speed up"
    elif reached:
        sentence += ", and collect every goal"
    elif timed_out:
        sentence += ", but miss at least one deadline"
    return sentence + "."


def time_line(time_context: str) -> str:
    """Short clock line from the shared budget phrase, when one was recorded."""
    if not time_context:
        return ""
    budget = _between(time_context, "countdown budget: ", " remaining")
    delay = _between(time_context, "dodeling delay: ", "s")
    if not budget or "/" not in budget:
        return ""
    left, total = budget.split("/", 1)
    line = f"Time left until the last deadline: {left} of {total}."
    try:
        waited = float(delay) if delay else 0.0
    except ValueError:
        waited = 0.0
    if waited > 0:
        line += f" Waiting so far on this move: {delay} seconds."
    return line


def _between(text: str, start: str, end: str) -> str:
    if start not in text:
        return ""
    rest = text.split(start, 1)[1]
    return rest.split(end, 1)[0].strip()


def _ending(reached: bool, timed_out: bool, *, speedup_only: bool = False) -> str:
    if reached and speedup_only:
        return "This path collects every goal only if we speed up."
    if reached:
        return "This path collects every goal."
    if timed_out:
        return "This path misses at least one deadline."
    return "The path stops before a clear ending."


def plan_note(plan: PlanNextExplanation) -> str:
    opening = f"Move {plan.chosen_action}"
    if plan.chosen_on_goal:
        opening += " into a goal"
    lines = [opening + ".", ""]
    lines.append(route_sentence(
        plan.path,
        reached=plan.reached_goal,
        timed_out=plan.timed_out,
        speedup_only=plan.speedup_only,
    ))
    if plan.path:
        lines.append(_ending(plan.reached_goal, plan.timed_out, speedup_only=plan.speedup_only))
    clock = time_line(plan.time_context)
    if clock:
        lines += ["", clock]
    return "\n".join(lines)


def contrast_note(contrast: ContrastiveExplanation) -> str:
    chosen = contrast.chosen_action
    if contrast.foil_action is None:
        lines = [
            "Chosen move",
            f"Move {chosen}.",
            "",
            "Alternative move",
            "No other move was considered.",
        ]
    else:
        foil = contrast.foil_action
        gap = contrast.chosen_q - contrast.foil_q
        lines = [
            "Chosen move",
            f"{chosen.capitalize()} is expected to return {contrast.chosen_q:+.1f}.",
            route_sentence(
                contrast.chosen_path,
                reached=contrast.chosen_reached_goal,
                timed_out=contrast.chosen_timed_out,
                speedup_only=contrast.chosen_speedup_only,
            ),
            "",
            "Alternative move",
            f"{foil.capitalize()} is expected to return {contrast.foil_q:+.1f}.",
            route_sentence(
                contrast.foil_path,
                reached=contrast.foil_reached_goal,
                timed_out=contrast.foil_timed_out,
                speedup_only=contrast.foil_speedup_only,
            ),
            "",
            "Comparison",
            f"{chosen.capitalize()} is ahead by {gap:+.1f}.",
        ]
        difference = _largest_difference(contrast)
        if difference:
            lines.append(difference)
    clock = time_line(contrast.time_context)
    if clock:
        lines += ["", clock]
    return "\n".join(lines)


def _largest_difference(contrast: ContrastiveExplanation) -> str:
    if not contrast.component_delta:
        return ""
    name, delta = max(contrast.component_delta.items(), key=lambda item: abs(item[1]))
    if abs(delta) < 0.5:
        return ""
    chosen = contrast.chosen_components.get(name, 0.0)
    foil_value = contrast.foil_components.get(name, 0.0)
    label = _PART.get(name, name)
    return (
        f"The largest difference is {label}: "
        f"{contrast.chosen_action} {chosen:+.1f}, {contrast.foil_action} {foil_value:+.1f}."
    )


def value_note(val: ValExplanation) -> str:
    lines = [
        f"Move {val.chosen_action}.",
        "",
        "Expected return from here:",
        f"Movement {_signed(val.q_components.get('step', 0.0))}.",
        f"Waiting {_signed(val.q_components.get('dodeling', 0.0))}.",
        f"Goal payoff {_signed(val.q_components.get('goal', 0.0))}.",
        "",
        _dominant_line(val.dominant),
    ]
    clock = time_line(val.time_context)
    if clock:
        lines += ["", clock]
    return "\n".join(lines)


def _signed(value: float) -> str:
    return f"{value:+.1f}"


def _dominant_line(dominant: list[str]) -> str:
    labels = [_PART.get(name, name) for name in dominant]
    if not labels:
        return "No part of the return stands out."
    if len(labels) == 1:
        return f"Most of the return is {labels[0]}."
    if len(labels) == 2:
        return f"The return comes from {labels[0]} and {labels[1]}."
    return "The return comes from " + ", ".join(labels[:-1]) + f", and {labels[-1]}."


def clear_note(
    plan: PlanNextExplanation,
    contrast: ContrastiveExplanation,
    val: ValExplanation,
) -> str:
    """Every note, in the order a reader needs: the move, the path, the alternative, the return."""
    parts = [
        plan_note(plan),
        "Why not the other move",
        _contrast_body(contrast),
        "What the return is made of",
        _value_body(val),
    ]
    return "\n\n".join(parts)


def _contrast_body(contrast: ContrastiveExplanation) -> str:
    return contrast_note(contrast)


def _value_body(val: ValExplanation) -> str:
    text = value_note(val)
    first, _, rest = text.partition("\n")
    if first.lower().startswith("move "):
        return rest.strip() or first
    return text


def note_for(
    mode: str,
    *,
    plan: PlanNextExplanation,
    contrast: ContrastiveExplanation,
    val: ValExplanation,
) -> str:
    if mode == "plan_next":
        return plan_note(plan)
    if mode == "contrastive":
        return contrast_note(contrast)
    if mode == "val":
        return value_note(val)
    if mode == "clear":
        return clear_note(plan, contrast, val)
    raise ValueError(f"unknown explanation mode {mode!r}")
