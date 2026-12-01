"""Grid world where reward captures time — stochastic special cells (appear prob alpha, disappear prob beta)."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from typing import Any

from time_aware_mcts.mdp.types import (
    LATE,
    MISSED,
    MOVES,
    ON_TIME,
    PENDING,
    Action,
    Components,
    Goal,
    Grid_Loc,
    SpecialCell,
    State,
    accumulated_time_cost,
    clock_strictly_above,
    elapsed_time,
)


class GridWorld:
    # Time is the accumulated movement and idling rewards stored in the state:
    # C(s) = R_step + R_idling, elapsed time is -C(s). Goal payoffs are not part
    # of that clock. An on-time goal pays its reward on the step that collects it.
    # A pending goal whose deadline has been reached becomes MISSED, and the
    # episode ends once no goal is pending.

    def all_goals_collected(self, state: State) -> bool:
        return all(status in (ON_TIME, LATE) for status in state.goals)

    def any_goal_missed(self, state: State) -> bool:
        return MISSED in state.goals

    def is_done(self, state: State) -> bool:
        return PENDING not in state.goals

    def terminal_goal_payoff(self, state: State) -> float:
        """Reward of every goal already collected on time. Late and missed goals pay nothing."""
        return sum(goal.reward for goal, status in zip(self.goals, state.goals) if status == ON_TIME)

    @property
    def horizon(self) -> float:
        """Time from the start of an episode until the last goal deadline."""
        return -min(goal.threshold for goal in self.goals)

    def rollout_horizon(self) -> int:
        """Steps that exhaust every deadline at the fastest movement and no future delay.

        H = ceil(-min(deadlines) / (|base step cost| * e_min)). ``e_min`` is the
        smallest positive movement-cost multiplier among walking and every vehicle.
        This is an upper barrier on a configured rollout depth, not a minimum.
        A rollout that stops at a terminal state should not reach this bound.
        """
        override = getattr(self, "_rollout_horizon_override", None)
        if override is not None:
            return int(override)
        latest = -min(goal.threshold for goal in self.goals)
        multipliers = [self.default_effect, *(cell.effect for cell in self.special.values())]
        positive = [multiplier for multiplier in multipliers if multiplier > 0.0]
        e_min = min(positive) if positive else self.default_effect
        fastest_step = abs(self.step_reward) * e_min
        if fastest_step <= 0.0 or latest <= 0.0:
            return 1
        # Pull values that are an integer up to rounding error back onto it
        # before ceil, so the bound is not one step too large or too small.
        return max(1, math.ceil(latest / fastest_step - 1e-9))

    def budget_left(self, state: State, live_delay: float = 0.0) -> float:
        """Time left until the last pending goal expires (0 when no goal is pending).

        ``live_delay`` is decision time already spent on the current move and not
        yet written into the state.
        """
        thresholds = [g.threshold for g, s in zip(self.goals, state.goals) if s == PENDING]
        if not thresholds:
            return 0.0
        clock = accumulated_time_cost(state) - live_delay
        return max(0.0, clock - min(thresholds))

    def episode_return(self, state: State | None = None) -> float:
        """Sum of the three reward components so far: movement, idling, and on-time goals."""
        state = self._state if state is None else state
        return accumulated_time_cost(state) + self.terminal_goal_payoff(state)

    def elapsed(self, state: State | None = None) -> float:
        return elapsed_time(self._state if state is None else state)

    def goal_index_at(self, loc: Grid_Loc) -> int | None:
        for idx, goal in enumerate(self.goals):
            if goal.loc == loc:
                return idx
        return None

    def has_vehicle(self, state: State) -> bool:
        return not math.isinf(state.fuel)

    def vehicle_steps_left(self, state: State) -> int:
        """Steps (including the next one) still taken at the vehicle's effect; 0 when on foot."""
        if not self.has_vehicle(state):
            return 0
        return int(state.fuel // self.fuel_per_step)

    def __init__(
        self,
        rows: int = 5,
        cols: int = 5,
        start: Grid_Loc = (0, 0),
        goals: list[Goal] | None = None,
        walls: set[Grid_Loc] | None = None,
        special: Iterable[SpecialCell] | None = None,
        step_reward: float = -1.0,
        default_effect: float = 1.0,
        fuel_per_step: float = 1.0,
        alpha: float = 0.1,
        beta: float = 0.05,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.start = start
        self.walls = walls or set()

        self.goals = goals if goals is not None else [
            Goal((rows - 1, cols - 1), threshold=-50.0, reward=100.0)
        ]

        self.default_effect = default_effect
        self.fuel_per_step = fuel_per_step
        self.special: dict[Grid_Loc, SpecialCell] = {cell.loc: cell for cell in special or ()}

        # Probabilities for special cells:
        # alpha: probability an inactive cell appears
        # beta: probability an active cell disappears
        self.alpha = float(alpha)
        self.beta = float(beta)

        self.step_reward = step_reward  # Negative cost per step (e.g., -1.0)

        self._state = self.initial_state()

    def initial_state(self) -> State:
        return State(
            loc=self.start,
            active_special=tuple(sorted(self.special)),
            goals=(PENDING,) * len(self.goals),
            effect=self.default_effect,
            fuel=math.inf,
            R_step=0.0,
            R_idling=0.0,
        )

    @property
    def current_state(self) -> State:
        return self._state

    @property
    def cumulative_reward(self) -> float:
        """Episode return derived from the state. This is not the clock."""
        return self.episode_return()

    def reset(self) -> State:
        self._state = self.initial_state()
        return self._state

    def actions(self, state: State) -> list[Action]:
        return list(MOVES)

    def _next_loc_after_action(self, loc: Grid_Loc, action: Action) -> Grid_Loc:
        dr, dc = MOVES[action]
        r, c = loc
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.walls:
            return (nr, nc)
        return loc

    def sample_special_cells(
        self,
        active_special_cells: tuple[Grid_Loc, ...],
        stepped_loc: Grid_Loc | None = None,
        rng: random.Random | None = None,
    ) -> tuple[Grid_Loc, ...]:
        """Stochastically update active special cells:
        - Inactive cells appear with probability alpha.
        - Active cells disappear with probability beta.
        - If stepped_loc was stepped on, it was consumed (starts transition inactive).
        """
        if not self.special:
            return ()

        # Deterministic fallback when both probabilities are 0
        if self.alpha <= 0.0 and self.beta <= 0.0:
            if stepped_loc is not None and stepped_loc in active_special_cells:
                return tuple(c for c in active_special_cells if c != stepped_loc)
            return active_special_cells

        roll = rng.random if rng is not None else random.random
        active_set = set(active_special_cells)
        if stepped_loc is not None and stepped_loc in active_set:
            active_set.remove(stepped_loc)

        result_set: set[Grid_Loc] = set()
        for cell in self.special.keys():
            if cell in active_set:
                # Active cell: disappears with probability beta (stays with 1 - beta)
                if roll() >= self.beta:
                    result_set.add(cell)
            else:
                # Inactive cell: appears with probability alpha
                if roll() < self.alpha:
                    result_set.add(cell)

        return tuple(sorted(result_set))

    def _update_goals(
        self, goals: tuple[int, ...], loc: Grid_Loc, clock: float
    ) -> tuple[int, ...]:
        """Update statuses from C(next). Reaching a deadline exactly is late.

        A pending goal reached strictly before its deadline becomes ON_TIME.
        A pending or missed goal reached at or after its deadline becomes LATE.
        A pending goal that was not reached and whose deadline has passed becomes
        MISSED. Every other status is kept.
        """
        idx = self.goal_index_at(loc)
        if idx is not None and goals[idx] in (PENDING, MISSED):
            status = ON_TIME if clock_strictly_above(clock, self.goals[idx].threshold) else LATE
            goals = goals[:idx] + (status,) + goals[idx + 1:]
        return tuple(
            MISSED if status == PENDING and not clock_strictly_above(clock, goal.threshold) else status
            for goal, status in zip(self.goals, goals)
        )

    def _next_state_after_action(
        self,
        state: State,
        action: Action,
        rng: random.Random | None = None,
        decision_time: float = 0.0,
        forgive_pause: float = 0.0,
    ) -> tuple[State, float, float]:
        """Return the successor and the immediate movement and idling rewards.

        The movement cost uses the multiplier already in ``state``. Collecting a
        vehicle changes the multiplier only for later movements. The input state
        is not modified.
        """
        immediate_step = self.step_reward * state.effect
        immediate_idling = -float(decision_time)

        # burn fuel for the step just taken; abandon the vehicle if it can't make another step
        new_effect, new_fuel = state.effect, state.fuel - self.fuel_per_step
        if new_fuel < self.fuel_per_step:
            new_effect, new_fuel = self.default_effect, math.inf

        new_loc = self._next_loc_after_action(state.loc, action)
        stepped_on = new_loc in state.active_special
        # picking up a special cell switches to its vehicle with a full tank
        if stepped_on:
            cell = self.special[new_loc]
            new_effect, new_fuel = cell.effect, cell.fuel

        next_state = State(
            loc=new_loc,
            active_special=self.sample_special_cells(
                state.active_special,
                stepped_loc=new_loc if stepped_on else None,
                rng=rng,
            ),
            goals=self._update_goals(
                state.goals,
                new_loc,
                state.R_step + immediate_step + state.R_idling + immediate_idling + forgive_pause,
            ),
            effect=new_effect,
            fuel=new_fuel,
            R_step=state.R_step + immediate_step,
            R_idling=state.R_idling + immediate_idling,
        )
        return next_state, immediate_step, immediate_idling

    def reward_components(
        self,
        from_state: State,
        next_state: State,
        decision_time: float = 0.0,
        *,
        step_reward: float | None = None,
        idling_reward: float | None = None,
    ) -> Components:
        """Immediate reward vector. These are the transition's increments, not C(s)."""
        step_cost = self.step_reward * from_state.effect if step_reward is None else step_reward
        dodeling_cost = -float(decision_time) if idling_reward is None else idling_reward

        goal_cost = sum(
            goal.reward
            for goal, before, after in zip(self.goals, from_state.goals, next_state.goals)
            if after == ON_TIME and before != ON_TIME
        )

        return {
            "step": step_cost,
            "dodeling": dodeling_cost,
            "goal": goal_cost,
        }

    def sample_transition(
        self,
        state: State,
        action: Action,
        rng: random.Random | None = None,
        decision_time: float = 0.0,
        forgive_pause: float = 0.0,
    ) -> tuple[State, Components, bool]:
        """transition(state, action, decision_delay). The clock is updated inside the successor.

        ``forgive_pause`` is seconds of idling counted in the return but left out
        of the goal-status clock. The real environment passes 0.
        """
        next_state, immediate_step, immediate_idling = self._next_state_after_action(
            state, action, rng=rng, decision_time=decision_time, forgive_pause=forgive_pause
        )
        comps = self.reward_components(
            state,
            next_state,
            decision_time=decision_time,
            step_reward=immediate_step,
            idling_reward=immediate_idling,
        )
        return next_state, comps, self.is_done(next_state)

    def step(self, action: Action, decision_time: float = 0.0) -> tuple[State, float, bool, dict[str, Any]]:
        next_state, comps, done = self.sample_transition(
            self._state, action, decision_time=decision_time
        )
        reward = sum(comps.values())
        self._state = next_state
        return next_state, reward, done, {
            "components": comps,
            "cumulative_reward": self.episode_return(),
            "elapsed_time": self.elapsed(),
            "decision_time": decision_time,
        }
