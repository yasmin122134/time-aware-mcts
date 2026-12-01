"""Root action selection by visit count, and UCB scores used during tree selection."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from time_aware_mcts.mdp.types import Action

if TYPE_CHECKING:
    from time_aware_mcts.mcts.search import Node


def ucb_score(parent_visits: int, child: Node, c_puct: float) -> float:
    if child.visits == 0:
        return math.inf
    return child.q_mean() + c_puct * math.sqrt(
        math.log(parent_visits + 1) / child.visits
    )


def _root_stats(root: Node) -> list[tuple[Action, int, float]]:
    return [
        (action, child.visits, child.q_mean())
        for action, child in root.children.items()
    ]


def _require_stats(root: Node) -> list[tuple[Action, int, float]]:
    stats = _root_stats(root)
    if not stats:
        raise ValueError("no children at root — run simulations first")
    return stats


def best_action_from_visits(root: Node) -> Action:
    """Most simulations went through this edge."""
    return max(_require_stats(root), key=lambda item: item[1])[0]


def pick_root_action(root: Node) -> Action:
    return best_action_from_visits(root)


def second_best_foil(root: Node, chosen: Action) -> Action | None:
    """Best alternative root child by Q (tie-break visits); None if no alternative."""
    remaining = [
        (action, child.visits, child.q_mean())
        for action, child in root.children.items()
        if action != chosen
    ]
    if not remaining:
        return None
    return max(remaining, key=lambda item: (item[2], item[1]))[0]
