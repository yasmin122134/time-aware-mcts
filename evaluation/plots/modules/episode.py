"""Play one episode and return a plain dict of metrics."""

from __future__ import annotations

import random
import statistics
import sys
from pathlib import Path

MODULES_DIR = Path(__file__).resolve().parent
PLOTS_ROOT = MODULES_DIR.parent
PROJECT_ROOT = PLOTS_ROOT.parent.parent
for _path in (PROJECT_ROOT, PLOTS_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from modules.agents import make_agent
from time_aware_mcts.mdp.config import (
    build_mdp,
    load_params,
    planner_dict,
    test_grid_label,
    test_grid_path,
)
from time_aware_mcts.mdp.types import ON_TIME


def planner(sims: int | None = None, delay: float | None = None, **overrides) -> dict:
    """Defaults come from the JSON config; sims/delay/overrides replace selected fields."""
    settings = planner_dict(test_grid_path())
    if sims is not None:
        settings["num_simulations"] = int(sims)
    if delay is not None:
        settings["expected_decision_time"] = float(delay)
    settings.update(overrides)
    return settings


def grid_tags() -> dict:
    params = load_params(test_grid_path())
    return {
        "factor_grid": test_grid_label(),
        "factor_rows": params.rows,
        "factor_cols": params.cols,
    }


def run_episode(
    agent_name: str,
    planner_settings: dict,
    *,
    actual_delay: float,
    env_seed: int,
    configuration: str,
    **extra,
) -> dict:
    """Reset the configured grid, play until done, return one row."""
    mdp = build_mdp(load_params(test_grid_path()))
    mdp.reset()
    agent = make_agent(agent_name, planner_settings)
    agent.reset(env_seed + 10_000)
    rng = random.Random(env_seed)

    planning_times = []
    goal_payoff = 0.0
    steps = 0
    while not mdp.is_done(mdp.current_state) and steps < 250:
        decision = agent.act(mdp)
        planning_times.append(decision.planning_time)
        previous = mdp.current_state
        next_state, comps, _done = mdp.sample_transition(
            previous,
            decision.action,
            rng=rng,
            decision_time=actual_delay,
        )
        mdp._state = next_state
        goal_payoff += comps["goal"]
        steps += 1

    final = mdp.current_state
    n_goals = len(final.goals)
    return {
        "configuration": configuration,
        "agent": agent.name,
        "env_seed": env_seed,
        "total_reward": mdp.episode_return(),
        "total_goal_payoff": goal_payoff,
        "on_time_proportion": (final.goals.count(ON_TIME) / n_goals) if n_goals else 0.0,
        "mean_planning_time": statistics.fmean(planning_times) if planning_times else 0.0,
        "planning_times": planning_times,
        **grid_tags(),
        **extra,
    }
