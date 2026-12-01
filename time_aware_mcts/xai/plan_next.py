"""
Plan-Next explanations.

Pipeline:
  most_visited_child → extract_plan_path → plan_next_explanation
"""

from __future__ import annotations

from dataclasses import dataclass, field

from time_aware_mcts.mcts.action_select import pick_root_action
from time_aware_mcts.mcts.search import Node
from time_aware_mcts.mcts.settings import MCTSSettings
from time_aware_mcts.mdp.types import (
    ON_TIME,
    Action,
    State,
    accumulated_time_cost,
    clock_strictly_above,
)
from time_aware_mcts.xai.phrasing import budget_left, time_budget_line


@dataclass(frozen=True)
class PlanStep:
    action: Action
    state: State
    visits: int
    q_mean: float
    budget_remaining: float | None = None
    time_after: int | None = None
    on_goal: bool = False


@dataclass(frozen=True)
class PlanNextExplanation:
    chosen_action: Action
    path: list[PlanStep] = field(default_factory=list)
    reached_goal: bool = False
    timed_out: bool = False
    time_context: str = ""
    chosen_on_goal: bool = False
    speedup_only: bool = False


def most_visited_child(node: Node) -> Node | None:
    if not node.children:
        return None
    return max(node.children.values(), key=lambda child: child.visits)


def extract_plan_path(
    start: Node,
    *,
    max_depth: int = 6,
    min_visits: int = 2,
    mdp=None,
) -> list[PlanStep]:
    path: list[PlanStep] = []
    node = start
    depth = 0
    while True:
        if node.is_terminal:
            break
        child = most_visited_child(node)
        if child is None or child.visits < min_visits or len(path) >= max_depth:
            break
        path.append(
            PlanStep(
                action=child.parent_action,
                state=child.state,
                visits=child.visits,
                q_mean=child.q_mean(),
                budget_remaining=(
                    budget_left(mdp, child.state) if mdp is not None else None
                ),
                time_after=depth + 1,
                on_goal=_lands_on_goal(mdp, node.state, child.state),
            )
        )
        node = child
        depth += 1
    return path


def _lands_on_goal(mdp, before: State, after: State) -> bool:
    """True when this step arrives on a goal cell."""
    if mdp is None or after.loc == before.loc:
        return False
    return mdp.goal_index_at(after.loc) is not None


def collects_only_if_faster(mdp, states: list[State], nominal: float) -> bool:
    """True when a goal is on time only because optimistic fallback forgave pauses.

    The return still contains the modeled pause. ``nominal`` is that pause;
    with none, the status used the same clock as the return.
    """
    if mdp is None or nominal <= 0 or len(states) < 2:
        return False
    previous = states[0]
    for state in states[1:]:
        full_clock = accumulated_time_cost(state)
        for index, (before, after) in enumerate(zip(previous.goals, state.goals)):
            deadline = mdp.goals[index].threshold
            if after == ON_TIME and before != after and not clock_strictly_above(full_clock, deadline):
                return True
        previous = state
    return False


def _path_outcome(mdp, node: Node) -> tuple[bool, bool]:
    if mdp is None:
        return node.is_terminal, False
    return mdp.all_goals_collected(node.state), mdp.any_goal_missed(node.state)


def plan_next_explanation(
    root: Node,
    *,
    mdp=None,
    settings: MCTSSettings | None = None,
    decision_time: float | None = None,
    max_depth: int = 6,
    min_visits: int = 2,
) -> PlanNextExplanation:
    chosen = pick_root_action(root)
    chosen_child = root.children[chosen]
    path = extract_plan_path(
        chosen_child,
        max_depth=max_depth,
        min_visits=min_visits,
        mdp=mdp,
    )

    node = chosen_child
    for step in path:
        if node.is_terminal:
            break
        node = node.children[step.action]

    reached_goal, timed_out = _path_outcome(mdp, node)
    walked = [chosen_child.state]
    cursor = chosen_child
    for step in path:
        if cursor.is_terminal or step.action not in cursor.children:
            break
        cursor = cursor.children[step.action]
        walked.append(cursor.state)
    # Optimistic fallback (imagine_pauses) forgave decision delays in this search.
    # If a goal is on time only thanks to that, say we must speed up.
    pause = (
        float(settings.expected_decision_time)
        if settings is not None and root.imagine_pauses
        else 0.0
    )
    speedup_only = reached_goal and collects_only_if_faster(mdp, walked, pause)
    chosen_on_goal = _lands_on_goal(mdp, root.state, chosen_child.state)
    time_context = time_budget_line(mdp, decision_time=decision_time) if mdp is not None else ""
    return PlanNextExplanation(
        chosen,
        path,
        reached_goal,
        timed_out,
        time_context,
        chosen_on_goal,
        speedup_only,
    )
