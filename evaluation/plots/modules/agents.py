"""Baseline agents used by the plot experiments."""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass

from time_aware_mcts.mcts.env import planning_actions, travel_time
from time_aware_mcts.mcts.search import optimistic_deadline, plan_at_state
from time_aware_mcts.mcts.settings import settings_from_planner
from time_aware_mcts.mdp.grid_world import GridWorld
from time_aware_mcts.mdp.types import MOVES, PENDING, accumulated_time_cost


def planner_settings(planner: dict):
    return settings_from_planner(planner)


@dataclass
class ActionResult:
    action: str
    planning_time: float
    fallback: bool


def _bfs_first_action(mdp: GridWorld, origin: tuple[int, int], target: tuple[int, int]) -> str | None:
    parent: dict[tuple[int, int], tuple[tuple[int, int], str] | None] = {origin: None}
    queue: deque[tuple[int, int]] = deque([origin])
    while queue:
        loc = queue.popleft()
        if loc == target:
            break
        for action, _delta in MOVES.items():
            nxt = mdp._next_loc_after_action(loc, action)
            if nxt == loc or nxt in parent:
                continue
            parent[nxt] = (loc, action)
            queue.append(nxt)
    if target not in parent:
        return None
    cursor = target
    first = None
    while parent[cursor] is not None:
        previous, action = parent[cursor]
        first = action
        cursor = previous
    return first


def _path_length(mdp: GridWorld, origin: tuple[int, int], target: tuple[int, int]) -> int:
    distance = {origin: 0}
    queue: deque[tuple[int, int]] = deque([origin])
    while queue:
        loc = queue.popleft()
        if loc == target:
            return distance[loc]
        for action in MOVES:
            nxt = mdp._next_loc_after_action(loc, action)
            if nxt == loc or nxt in distance:
                continue
            distance[nxt] = distance[loc] + 1
            queue.append(nxt)
    return 10**9


class RandomAgent:
    name = "random"

    def __init__(self, planner: dict | None = None):
        self._rng = random.Random(0)

    def reset(self, planner_seed: int) -> None:
        self._rng = random.Random(planner_seed)

    def act(self, mdp: GridWorld) -> ActionResult:
        started = time.perf_counter()
        actions = planning_actions(mdp, mdp.current_state)
        action = self._rng.choice(actions)
        return ActionResult(action, time.perf_counter() - started, False)


class GreedyAgent:
    name = "greedy"

    def __init__(self, planner: dict | None = None):
        pass

    def reset(self, planner_seed: int) -> None:
        return None

    def act(self, mdp: GridWorld) -> ActionResult:
        started = time.perf_counter()
        state = mdp.current_state
        pending = [
            (idx, goal)
            for idx, (goal, status) in enumerate(zip(mdp.goals, state.goals))
            if status == PENDING
        ]
        ranked = []
        for idx, goal in pending:
            action = _bfs_first_action(mdp, state.loc, goal.loc)
            if action is None:
                continue
            # Prefer shorter BFS path, then higher reward, then lower goal index.
            ranked.append((_path_length(mdp, state.loc, goal.loc), -goal.reward, idx, action))
        action = min(ranked)[3] if ranked else planning_actions(mdp, state)[0]
        return ActionResult(action, time.perf_counter() - started, False)


class DeadlineGreedyAgent:
    name = "deadline_greedy"

    def __init__(self, planner: dict | None = None):
        self.estimated_decision_delay = float((planner or {}).get("expected_decision_time", 0.0))

    def reset(self, planner_seed: int) -> None:
        return None

    def act(self, mdp: GridWorld) -> ActionResult:
        started = time.perf_counter()
        state = mdp.current_state
        clock = accumulated_time_cost(state)
        pending = [
            (idx, goal)
            for idx, (goal, status) in enumerate(zip(mdp.goals, state.goals))
            if status == PENDING
        ]
        ranked = []
        for idx, goal in pending:
            action = _bfs_first_action(mdp, state.loc, goal.loc)
            if action is None:
                continue
            steps = _path_length(mdp, state.loc, goal.loc)
            travel = travel_time(mdp, state, steps, self.estimated_decision_delay)
            remaining = clock - goal.threshold
            feasible = travel < remaining
            slack = remaining - travel
            # Prefer feasible, then least slack if feasible / least late if not, then higher reward.
            ranked.append((0 if feasible else 1, slack if feasible else -slack, -goal.reward, idx, action))
        action = min(ranked)[4] if ranked else planning_actions(mdp, state)[0]
        return ActionResult(action, time.perf_counter() - started, False)


class TimeAwareAgent:
    name = "time_aware"

    def __init__(self, planner: dict, *, force_zero_delay: bool = False):
        self.planner = dict(planner)
        if force_zero_delay:
            self.name = "mcts_no_delay"
            self.planner["expected_decision_time"] = 0.0
        self._step = 0
        self._seed = 0

    def reset(self, planner_seed: int) -> None:
        self._seed = planner_seed
        self._step = 0

    def act(self, mdp: GridWorld) -> ActionResult:
        settings = planner_settings(self.planner)
        fallback = optimistic_deadline(mdp, mdp.current_state, settings)
        started = time.perf_counter()
        action, _root = plan_at_state(
            mdp,
            mdp.current_state,
            num_simulations=int(self.planner["num_simulations"]),
            c_puct=float(self.planner["c_puct"]),
            gamma=float(self.planner["gamma"]),
            max_rollout_steps=int(self.planner["max_rollout_steps"]),
            seed=self._seed * 100_003 + self._step,
            settings=settings,
        )
        elapsed = time.perf_counter() - started
        self._step += 1
        return ActionResult(action, elapsed, fallback)


def make_agent(name: str, planner: dict):
    if name == "time_aware":
        return TimeAwareAgent(planner)
    if name == "mcts_no_delay":
        return TimeAwareAgent(planner, force_zero_delay=True)
    if name == "greedy":
        return GreedyAgent(planner)
    if name == "deadline_greedy":
        return DeadlineGreedyAgent(planner)
    if name == "random":
        return RandomAgent(planner)
    raise ValueError(f"unknown agent: {name}")
