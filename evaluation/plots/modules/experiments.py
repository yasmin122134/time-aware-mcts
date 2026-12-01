"""Simple experiment loops used by the plot scripts.

Defaults (episodes, delays, budgets, c values, planner) come from the JSON config
pointed to by ``plot_config.GRID_FILE``.
"""

from __future__ import annotations

from modules.episode import planner, run_episode
from time_aware_mcts.mdp.config import experiment_dict, planner_dict, test_grid_path


def _settings():
    path = test_grid_path()
    return planner_dict(path), experiment_dict(path)


def _progress(done: int, total: int) -> None:
    if done == total or done % 25 == 0:
        print(f"    {done}/{total}", flush=True)


def run_agent_comparison(*, episodes: int | None = None, sims: int | None = None) -> list[dict]:
    defaults, experiment = _settings()
    episodes = experiment["episodes"] if episodes is None else episodes
    sims = defaults["num_simulations"] if sims is None else sims
    actual = experiment["actual_decision_delay"]
    agents = (
        ("random", 0.0),
        ("greedy", 0.0),
        ("deadline_greedy", actual),
        ("mcts_no_delay", 0.0),
        ("time_aware", actual),
    )
    total = episodes * len(agents)
    rows = []
    print(f"agent_comparison: {total} episodes", flush=True)
    for agent, estimated in agents:
        for seed in range(episodes):
            rows.append(
                run_episode(
                    agent,
                    planner(sims, estimated),
                    actual_delay=actual,
                    env_seed=seed,
                    configuration=agent,
                    factor_actual_delay=actual,
                    factor_estimated_delay=estimated,
                )
            )
            _progress(len(rows), total)
    return rows


def run_delay_mismatch(
    *,
    episodes: int | None = None,
    sims: int | None = None,
    delays=None,
) -> list[dict]:
    defaults, experiment = _settings()
    episodes = experiment["episodes"] if episodes is None else episodes
    sims = defaults["num_simulations"] if sims is None else sims
    delays = experiment["delays"] if delays is None else delays
    total = episodes * len(delays) * len(delays)
    rows = []
    print(f"delay_mismatch: {total} episodes", flush=True)
    for estimated in delays:
        for actual in delays:
            name = f"est_{estimated:g}_act_{actual:g}"
            for seed in range(episodes):
                rows.append(
                    run_episode(
                        "time_aware",
                        planner(sims, estimated),
                        actual_delay=actual,
                        env_seed=seed,
                        configuration=name,
                        factor_estimated_delay=estimated,
                        factor_actual_delay=actual,
                    )
                )
                _progress(len(rows), total)
    return rows


def run_budget(*, episodes: int | None = None, budgets=None) -> list[dict]:
    _defaults, experiment = _settings()
    episodes = experiment["episodes"] if episodes is None else episodes
    budgets = experiment["budgets"] if budgets is None else budgets
    delay = experiment["actual_decision_delay"]
    total = episodes * len(budgets)
    rows = []
    print(f"budget: {total} episodes", flush=True)
    for budget in budgets:
        for seed in range(episodes):
            rows.append(
                run_episode(
                    "time_aware",
                    planner(budget, delay),
                    actual_delay=delay,
                    env_seed=seed,
                    configuration=f"n_{budget}",
                    factor_num_simulations=budget,
                    factor_actual_delay=delay,
                    factor_estimated_delay=delay,
                )
            )
            _progress(len(rows), total)
    return rows


def run_ablation(*, episodes: int | None = None, sims: int | None = None) -> list[dict]:
    defaults, experiment = _settings()
    episodes = experiment["episodes"] if episodes is None else episodes
    sims = defaults["num_simulations"] if sims is None else sims
    delay = experiment["actual_decision_delay"]
    variants = {
        "full": {},
        "random_rollout": {"goal_rollout_epsilon": 1.0},
        "no_reachability_filter": {"reachability_filter": False},
        "no_vehicle_bias": {"vehicle_rollout_bias": False},
        "no_decision_delay": {"expected_decision_time": 0.0},
    }
    total = episodes * len(variants)
    rows = []
    print(f"ablation: {total} episodes", flush=True)
    for name, overrides in variants.items():
        for seed in range(episodes):
            rows.append(
                run_episode(
                    "time_aware",
                    planner(sims, delay, **overrides),
                    actual_delay=delay,
                    env_seed=seed,
                    configuration=name,
                    factor_variant=name,
                    factor_actual_delay=delay,
                )
            )
            _progress(len(rows), total)
    return rows


def run_c_puct(
    *,
    values=None,
    episodes: int | None = None,
    sims: int | None = None,
    decision_delay: float | None = None,
) -> list[dict]:
    defaults, experiment = _settings()
    episodes = experiment["episodes"] if episodes is None else episodes
    sims = defaults["num_simulations"] if sims is None else sims
    values = experiment["c_values"] if values is None else values
    decision_delay = (
        experiment["actual_decision_delay"] if decision_delay is None else decision_delay
    )
    total = episodes * len(values)
    rows = []
    print(f"c_puct: {total} episodes", flush=True)
    for value in values:
        for seed in range(episodes):
            rows.append(
                run_episode(
                    "time_aware",
                    planner(sims, decision_delay, c_puct=float(value)),
                    actual_delay=decision_delay,
                    env_seed=seed,
                    configuration=f"c_{value:g}",
                    factor_c_puct=float(value),
                    factor_num_simulations=sims,
                    factor_actual_delay=decision_delay,
                    factor_estimated_delay=decision_delay,
                )
            )
            _progress(len(rows), total)
    return rows


def run_gamma(
    *,
    values=None,
    episodes: int | None = None,
    sims: int | None = None,
    decision_delay: float | None = None,
) -> list[dict]:
    defaults, experiment = _settings()
    episodes = experiment["episodes"] if episodes is None else episodes
    sims = defaults["num_simulations"] if sims is None else sims
    values = experiment["gamma_values"] if values is None else values
    decision_delay = (
        experiment["actual_decision_delay"] if decision_delay is None else decision_delay
    )
    total = episodes * len(values)
    rows = []
    print(f"gamma: {total} episodes", flush=True)
    for value in values:
        for seed in range(episodes):
            rows.append(
                run_episode(
                    "time_aware",
                    planner(sims, decision_delay, gamma=float(value)),
                    actual_delay=decision_delay,
                    env_seed=seed,
                    configuration=f"gamma_{value:g}",
                    factor_gamma=float(value),
                    factor_num_simulations=sims,
                    factor_actual_delay=decision_delay,
                    factor_estimated_delay=decision_delay,
                )
            )
            _progress(len(rows), total)
    return rows


# Loaded from the JSON config for scripts that import the sweep lists directly
_EXPERIMENT = experiment_dict(test_grid_path())
DELAYS = _EXPERIMENT["delays"]
BUDGETS = _EXPERIMENT["budgets"]
C_VALUES = _EXPERIMENT["c_values"]
GAMMA_VALUES = _EXPERIMENT["gamma_values"]
