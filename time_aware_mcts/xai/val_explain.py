"""
VAL explanations.

Decomposed components:
  - "step": movement cost (scaled by the current vehicle's effect while it has fuel)
  - "dodeling": human decision-time cost
  - "goal": reward of each goal collected on time, paid on the step that collects it

Pipeline:
  q_components → to_probability_vector → dominant_components → val_explanation
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from time_aware_mcts.mcts.action_select import pick_root_action
from time_aware_mcts.mcts.search import Node
from time_aware_mcts.mdp.types import Action, Components
from time_aware_mcts.xai.phrasing import time_budget_line


@dataclass(frozen=True)
class ValExplanation:
    chosen_action: Action
    q_components: Components = field(default_factory=dict)
    probability_vector: dict[str, float] = field(default_factory=dict)
    dominant: list[str] = field(default_factory=list)
    time_context: str = ""


def to_probability_vector(components: Components) -> dict[str, float]:
    """|Q̄_i| / Σ|Q̄_j| — non-negative shares of total component magnitude."""
    total = sum(abs(v) for v in components.values())
    if total == 0.0:
        uniform = 1.0 / len(components)
        return {name: uniform for name in components}
    return {name: abs(value) / total for name, value in components.items()}


def jsd(p: list[float], q: list[float]) -> float:
    def kl(a: list[float], b: list[float]) -> float:
        total = 0.0
        for i in range(len(a)):
            if a[i] == 0:
                continue
            total += a[i] * math.log(a[i] / b[i])
        return total

    m = [0.5 * (p[i] + q[i]) for i in range(len(p))]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def dominant_components(prob_vector: dict[str, float]) -> list[str]:
    sorted_items = sorted(prob_vector.items(), key=lambda item: item[1], reverse=True)
    sorted_probs = [prob for _, prob in sorted_items]
    length = len(sorted_probs)
    best_k = 1
    best_dist = math.inf
    for k in range(1, length + 1):
        template = [1.0 / k] * k + [0.0] * (length - k)
        dist = jsd(sorted_probs, template)
        if dist < best_dist:
            best_k = k
            best_dist = dist
    return [name for name, _ in sorted_items[:best_k]]


def val_explanation(
    root: Node,
    *,
    mdp=None,
    decision_time: float | None = None,
) -> ValExplanation:
    chosen = pick_root_action(root)
    child = root.children[chosen]
    comps = child.q_components()
    prob = to_probability_vector(comps)
    dom = dominant_components(prob)
    time_context = time_budget_line(mdp, decision_time=decision_time) if mdp is not None else ""
    return ValExplanation(chosen, comps, prob, dom, time_context)
