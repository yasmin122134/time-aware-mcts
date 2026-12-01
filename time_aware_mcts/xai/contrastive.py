"""
Contrastive explanations.

Pipeline:
  second_best_foil → describe_future → contrastive_explanation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from time_aware_mcts.mcts.action_select import pick_root_action, second_best_foil
from time_aware_mcts.mcts.search import Node
from time_aware_mcts.mcts.settings import MCTSSettings
from time_aware_mcts.mdp.types import COMPONENTS, Action, Components
from time_aware_mcts.xai.plan_next import (
    PlanStep,
    _path_outcome,
    collects_only_if_faster,
    extract_plan_path,
)
from time_aware_mcts.xai.phrasing import time_budget_line

FoilFn = Callable[[Node, Action], Action | None]


@dataclass(frozen=True)
class ContrastiveExplanation:
    chosen_action: Action
    foil_action: Action | None
    chosen_q: float = 0.0
    foil_q: float = 0.0
    chosen_components: Components = field(default_factory=dict)
    foil_components: Components = field(default_factory=dict)
    chosen_path: list[PlanStep] = field(default_factory=list)
    foil_path: list[PlanStep] = field(default_factory=list)
    chosen_reached_goal: bool = False
    foil_reached_goal: bool = False
    chosen_timed_out: bool = False
    foil_timed_out: bool = False
    chosen_speedup_only: bool = False
    foil_speedup_only: bool = False
    time_context: str = ""
    component_delta: Components = field(default_factory=dict)


def describe_future(
    child: Node,
    *,
    mdp=None,
    max_depth: int = 6,
    min_visits: int = 2,
    pause: float = 0.0,
) -> tuple[list[PlanStep], bool, bool, bool]:
    path = extract_plan_path(
        child,
        max_depth=max_depth,
        min_visits=min_visits,
        mdp=mdp,
    )
    node = child
    walked = [child.state]
    for step in path:
        if node.is_terminal or step.action not in node.children:
            break
        node = node.children[step.action]
        walked.append(node.state)

    reached_goal, timed_out = _path_outcome(mdp, node)
    speedup_only = reached_goal and collects_only_if_faster(mdp, walked, pause)
    return path, reached_goal, timed_out, speedup_only


def contrastive_explanation(
    root: Node,
    *,
    mdp=None,
    settings: MCTSSettings | None = None,
    decision_time: float | None = None,
    foil_fn: FoilFn = second_best_foil,
    max_depth: int = 6,
    min_visits: int = 2,
) -> ContrastiveExplanation:
    chosen = pick_root_action(root)
    foil = foil_fn(root, chosen)
    time_context = time_budget_line(mdp, decision_time=decision_time) if mdp is not None else ""

    if foil is None:
        return ContrastiveExplanation(
            chosen_action=chosen,
            foil_action=None,
            time_context=time_context,
        )

    chosen_child = root.children[chosen]
    foil_child = root.children[foil]
    # Only when this search actually ran optimistic fallback (imagine_pauses).
    pause = (
        float(settings.expected_decision_time)
        if settings is not None and root.imagine_pauses
        else 0.0
    )

    chosen_path, chosen_reached, chosen_timeout, chosen_speedup = describe_future(
        chosen_child,
        mdp=mdp,
        max_depth=max_depth,
        min_visits=min_visits,
        pause=pause,
    )
    foil_path, foil_reached, foil_timeout, foil_speedup = describe_future(
        foil_child,
        mdp=mdp,
        max_depth=max_depth,
        min_visits=min_visits,
        pause=pause,
    )
    chosen_q = chosen_child.q_mean()
    foil_q = foil_child.q_mean()
    chosen_comps = chosen_child.q_components()
    foil_comps = foil_child.q_components()
    component_delta = {name: chosen_comps[name] - foil_comps[name] for name in COMPONENTS}
    return ContrastiveExplanation(
        chosen_action=chosen,
        foil_action=foil,
        chosen_q=chosen_q,
        foil_q=foil_q,
        chosen_components=chosen_comps,
        foil_components=foil_comps,
        chosen_path=chosen_path,
        foil_path=foil_path,
        chosen_reached_goal=chosen_reached,
        foil_reached_goal=foil_reached,
        chosen_timed_out=chosen_timeout,
        foil_timed_out=foil_timeout,
        chosen_speedup_only=chosen_speedup,
        foil_speedup_only=foil_speedup,
        time_context=time_context,
        component_delta=component_delta,
    )
