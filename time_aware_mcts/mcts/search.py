"""Component-vector MCTS with per-component value backups."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from time_aware_mcts.mcts.discount import DiscountSchedule, make_discount
from time_aware_mcts.mcts.action_select import pick_root_action, ucb_score
from time_aware_mcts.mcts.env import (
    is_terminal,
    planning_actions,
    reachable_goal_locs,
    sample_step,
)
from time_aware_mcts.mcts.rollout import goal_biased_rollout_components, zero_components
from time_aware_mcts.mcts.settings import MCTSSettings
from time_aware_mcts.mdp.types import COMPONENTS, Action, Components, State


@dataclass
class Node:
    """One node in the MCTS tree.

    ``state`` holds the full environment state, including the clock. ``reward_from_parent``
    is the immediate reward vector of the incoming edge. ``total_components`` accumulates
    simulated returns from that edge onward and does not include rewards already stored
    in an ancestor state.
    """

    state: State
    parent: Node | None = None
    parent_action: Action | None = None
    children: dict[Action, Node] = field(default_factory=dict)
    untried_actions: list[Action] = field(default_factory=list)
    visits: int = 0
    total_components: Components = field(default_factory=zero_components)
    _terminal: bool = False
    reward_from_parent: Components = field(default_factory=zero_components)
    forgiven_pause: float = 0.0  # idling seconds the deadline clock ignores along this path
    imagine_pauses: bool = False  # copied from the root; the root check is not repeated deeper in the tree

    @property
    def is_terminal(self) -> bool:
        return self._terminal

    def q_mean(self) -> float:
        if not self.visits:
            return 0.0
        return sum(self.total_components.values()) / self.visits

    def q_components(self) -> Components:
        if not self.visits:
            return {name: 0.0 for name in COMPONENTS}
        return {name: self.total_components[name] / self.visits for name in COMPONENTS}


def backup(
    path: list[Node], rollout_components: Components, discount: DiscountSchedule
) -> None:
    """``rollout_components`` is the return from the last node's incoming edge onward; each ancestor is
    credited with its own incoming edge reward plus the discounted return below it."""
    running = dict(rollout_components)
    for i in range(len(path) - 1, -1, -1):
        node = path[i]
        node.visits += 1
        for name in COMPONENTS:
            node.total_components[name] += running[name]
        if i > 0:
            parent = path[i - 1]
            gamma = discount.at(parent.state)
            running = {
                name: parent.reward_from_parent[name] + gamma * running[name] for name in COMPONENTS
            }


def select(root: Node, c_puct: float) -> tuple[list[Node], Node]:
    node = root
    path: list[Node] = [node]
    while not node.is_terminal:
        if node.untried_actions or not node.children:
            break
        node = max(
            node.children.values(),
            key=lambda ch: ucb_score(node.visits, ch, c_puct),
        )
        path.append(node)
    return path, node


def _shuffle_untried(node: Node, rng: random.Random) -> None:
    rng.shuffle(node.untried_actions)


def expand(
    mdp,
    node: Node,
    *,
    settings: MCTSSettings | None = None,
    rng: random.Random | None = None,
) -> tuple[Node, Components]:
    settings = settings or MCTSSettings.default()
    rng = rng or random.Random()
    if settings.shuffle_expand:
        _shuffle_untried(node, rng)

    action = node.untried_actions.pop()
    real_wait = node.parent is None and settings.root_decision_time is not None
    decision_time = settings.root_decision_time if real_wait else settings.expected_decision_time
    # The root already decided whether this search imagines pauses. A later node
    # does not turn that on, and time already spent on the current move stays real.
    imagined = node.imagine_pauses and not real_wait
    forgiven = node.forgiven_pause + (decision_time if imagined else 0.0)
    next_state, comps, done = sample_step(
        mdp, node.state, action, rng=rng, decision_time=decision_time, forgive_pause=forgiven
    )
    child = Node(
        state=next_state,
        parent=node,
        parent_action=action,
        untried_actions=[] if done else list(planning_actions(mdp, next_state)),
        reward_from_parent=dict(comps),
        forgiven_pause=forgiven,
        imagine_pauses=node.imagine_pauses,
    )
    child._terminal = done
    node.children[action] = child
    return child, comps


def _rollout(
    mdp,
    node: Node,
    *,
    discount: DiscountSchedule,
    max_rollout_steps: int,
    rng: random.Random,
    settings: MCTSSettings,
) -> Components:
    return goal_biased_rollout_components(
        mdp,
        node.state,
        discount=discount,
        max_steps=max_rollout_steps,
        rng=rng,
        epsilon=settings.goal_rollout_epsilon,
        decision_time=settings.expected_decision_time,
        imagine_pauses=node.imagine_pauses,
        forgive_pause=node.forgiven_pause,
        reachability_filter=settings.reachability_filter,
        vehicle_bias=settings.vehicle_rollout_bias,
    )


def run_one_simulation(
    mdp,
    root: Node,
    *,
    c_puct: float,
    gamma: float = 0.95,
    discount: DiscountSchedule | None = None,
    max_rollout_steps: int,
    rng: random.Random,
    settings: MCTSSettings | None = None,
) -> None:
    settings = settings or MCTSSettings.default()
    disc = discount or make_discount(gamma)
    max_rollout_steps = rollout_step_limit(mdp, max_rollout_steps)
    path, leaf = select(root, c_puct)
    if leaf.is_terminal:
        rollout_components = dict(leaf.reward_from_parent)
    elif leaf.untried_actions:
        child, comps = expand(mdp, leaf, settings=settings, rng=rng)
        path.append(child)
        if child.is_terminal:
            rollout_components = dict(comps)
        else:
            tail = _rollout(
                mdp,
                child,
                discount=disc,
                max_rollout_steps=max_rollout_steps,
                rng=rng,
                settings=settings,
            )
            edge_gamma = disc.at(leaf.state)
            rollout_components = {
                name: comps[name] + edge_gamma * tail[name] for name in COMPONENTS
            }
    else:
        rollout_components = _rollout(
            mdp,
            leaf,
            discount=disc,
            max_rollout_steps=max_rollout_steps,
            rng=rng,
            settings=settings,
        )
    backup(path, rollout_components, disc)


def make_root(
    mdp,
    root_state: State,
    *,
    settings: MCTSSettings | None = None,
    rng: random.Random | None = None,
) -> Node:
    settings = settings or MCTSSettings.default()
    rng = rng or random.Random()
    node = Node(
        state=root_state,
        untried_actions=list(planning_actions(mdp, root_state)),
        imagine_pauses=optimistic_deadline(mdp, root_state, settings),
    )
    node._terminal = is_terminal(mdp, root_state)
    if settings.shuffle_expand:
        _shuffle_untried(node, rng)
    return node


def root_action_stats(
    root: Node,
) -> list[tuple[Action, State, int, float, Components]]:
    """(action, child_state, visits, q_mean, q_components) sorted by visits."""
    stats = []
    for action, child in root.children.items():
        stats.append(
            (action, child.state, child.visits, child.q_mean(), child.q_components())
        )
    return sorted(stats, key=lambda item: item[2], reverse=True)


def rollout_step_limit(mdp, requested: int) -> int:
    """Cap a positive rollout request at the deadline horizon.

    A request of 0 disables the rollout. A smaller positive request is left as
    configured. A request above ``rollout_horizon`` is cut down to that barrier.
    The bound stays valid when the search assumes no future decision delay.
    """
    if requested <= 0:
        return 0
    return min(int(requested), mdp.rollout_horizon())


def optimistic_deadline(mdp, state: State, settings: MCTSSettings) -> bool:
    """True when no pending goal is reachable from this state at the modeled pause.

    Called once, for the search root. When it is true, every modeled pause in that
    search is still charged and is left out of the deadline clock. When it is
    false, later nodes keep the modeled pause in the deadline clock as well.
    Time spent on the current move and not yet stored is included in the check.
    """
    if not settings.optimistic_fallback or settings.expected_decision_time <= 0:
        return False
    return not reachable_goal_locs(
        mdp,
        state,
        settings.expected_decision_time,
        pending_delay=settings.root_decision_time or 0.0,
    )


def mcts_plan(
    mdp,
    root_state: State,
    *,
    num_simulations: int = 300,
    c_puct: float = 1.4,
    gamma: float = 0.95,
    max_rollout_steps: int = 60,
    seed: int | None = None,
    settings: MCTSSettings | None = None,
) -> tuple[Action, Node]:
    settings = settings or MCTSSettings.default()
    disc = make_discount(gamma)
    rng = random.Random(seed)
    root = make_root(mdp, root_state, settings=settings, rng=rng)
    for _ in range(num_simulations):
        run_one_simulation(
            mdp,
            root,
            c_puct=c_puct,
            discount=disc,
            max_rollout_steps=max_rollout_steps,
            rng=rng,
            settings=settings,
        )
    return pick_root_action(root), root


def plan_at_state(
    mdp,
    state: State,
    *,
    num_simulations: int = 50,
    c_puct: float = 1.4,
    gamma: float = 0.95,
    max_rollout_steps: int = 80,
    seed: int | None = None,
    settings: MCTSSettings | None = None,
) -> tuple[Action, Node]:
    settings = settings or MCTSSettings.default()
    if is_terminal(mdp, state):
        raise ValueError(
            f"cannot plan from terminal state {state!r}"
        )
    return mcts_plan(
        mdp,
        state,
        num_simulations=num_simulations,
        c_puct=c_puct,
        gamma=gamma,
        max_rollout_steps=max_rollout_steps,
        seed=seed,
        settings=settings,
    )
