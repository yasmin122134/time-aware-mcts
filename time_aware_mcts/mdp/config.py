"""Load JSON configs and build the grid MDP where reward captures time."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from time_aware_mcts.mdp.grid_world import GridWorld
from time_aware_mcts.mdp.types import Goal, Grid_Loc, SpecialCell

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT_CONFIG_PATH = CONFIGS_DIR / "grid.json"

# Research toggles: defaults match MCTSSettings; configs may override under "experiment".
_EXPERIMENT_TOGGLES = {
    "reachability_filter": True,
    "vehicle_rollout_bias": True,
    "optimistic_fallback": True,
    "shuffle_expand": True,
}


def _find_test_grid_pointer() -> Path:
    return Path(__file__).resolve().parents[2] / "evaluation" / "plots" / "plot_config.py"


def _test_grid_file() -> str:
    """Name set in evaluation/plots/plot_config.py."""
    pointer = _find_test_grid_pointer()
    if not pointer.exists():
        return "grid.json"
    spec = importlib.util.spec_from_file_location("plot_grid_config", pointer)
    if spec is None or spec.loader is None:
        return "grid.json"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = getattr(module, "GRID_FILE", getattr(module, "TEST_GRID_FILE", "grid.json"))
    if not isinstance(name, str) or not name.strip():
        return "grid.json"
    return name.strip()


def test_grid_path() -> Path:
    """Absolute path of the quantitative test grid."""
    return CONFIGS_DIR / _test_grid_file()


def test_grid_label() -> str:
    """CSV label for the test grid, relative to the package directory."""
    return f"configs/{_test_grid_file()}"


def _parse_loc(value: list[int]) -> Grid_Loc:
    if len(value) != 2:
        raise ValueError(f"expected [row, col], got {value!r}")
    return (int(value[0]), int(value[1]))


def load_json(path: Path | str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


@dataclass(frozen=True)
class GridParams:
    rows: int
    cols: int
    start: Grid_Loc
    goals: tuple[Goal, ...]
    walls: frozenset[Grid_Loc]

    special: tuple[SpecialCell, ...]
    default_effect: float
    fuel_per_step: float

    alpha: float = 0.1
    beta: float = 0.05
    step_reward: float = -1.0
    default_explanation: str = "llm"
    sim_delay_ms: int = 600

    # Core planner (normal play)
    gamma: float = 1.0
    c_puct: float = 90.0
    expected_decision_time: float = 0.5
    num_simulations: int = 200
    max_rollout_steps: int = 50
    goal_rollout_epsilon: float = 0.15


def _parse_goal(item: dict[str, Any]) -> Goal:
    return Goal(
        loc=_parse_loc(item["loc"]),
        threshold=float(item["threshold"]),
        reward=float(item["reward"]),
    )


def _parse_special(item: dict[str, Any]) -> SpecialCell:
    return SpecialCell(
        loc=_parse_loc(item["loc"]),
        effect=float(item["effect"]),
        fuel=float(item["fuel"]),
    )


def _planner_section(raw: dict[str, Any]) -> dict[str, Any]:
    """Planner fields may live under ``planner`` or at the top level (older configs)."""
    section = raw.get("planner")
    if isinstance(section, dict):
        return section
    return raw


def _rollout_steps(planner: dict[str, Any], raw: dict[str, Any]) -> int:
    if "max_rollout_steps" in planner:
        return int(planner["max_rollout_steps"])
    if "max_rollout_steps" in raw:
        return int(raw["max_rollout_steps"])
    return 50


def load_params(path: Path | str | None = None) -> GridParams:
    raw = load_json(path or DEFAULT_CONFIG_PATH)
    planner = _planner_section(raw)
    walls = frozenset(_parse_loc(w) for w in raw.get("walls", []))
    special = tuple(_parse_special(s) for s in raw.get("special", []))
    goals = tuple(_parse_goal(g) for g in raw["goals"])
    for goal in goals:
        if goal.threshold >= 0:
            raise ValueError(f"goal at {goal.loc} has threshold {goal.threshold}; deadlines must be negative")

    return GridParams(
        rows=int(raw["rows"]),
        cols=int(raw["cols"]),
        start=_parse_loc(raw.get("start", [0, 0])),
        goals=goals,
        walls=walls,
        special=special,
        default_effect=float(raw.get("default_effect", 1.0)),
        fuel_per_step=float(raw.get("fuel_per_step", 1.0)),
        alpha=float(raw.get("alpha", 0.1)),
        beta=float(raw.get("beta", 0.05)),
        step_reward=float(raw["step_reward"]),
        default_explanation=str(raw.get("default_explanation", "llm")),
        sim_delay_ms=int(raw.get("sim_delay_ms", 600)),
        gamma=float(planner.get("gamma", raw.get("gamma", 1.0))),
        c_puct=float(planner.get("c_puct", raw.get("c_puct", 90.0))),
        expected_decision_time=float(
            planner.get("expected_decision_time", raw.get("expected_decision_time", 0.5))
        ),
        num_simulations=int(planner.get("num_simulations", raw.get("num_simulations", 200))),
        max_rollout_steps=_rollout_steps(planner, raw),
        goal_rollout_epsilon=float(
            planner.get("goal_rollout_epsilon", raw.get("goal_rollout_epsilon", 0.15))
        ),
    )


def planner_dict(path: Path | str | None = None) -> dict[str, Any]:
    """Core planner settings for interactive play and quantitative experiments.

    Numeric fields come from the ``planner`` section (or top-level legacy keys).
    Research toggles come from ``experiment`` when present, else from ``planner``,
    else the built-in defaults. Both the UI and the plot agents should consume
    this mapping via ``settings_from_planner``.
    """
    path = path or test_grid_path()
    params = load_params(path)
    raw = load_json(path)
    planner = _planner_section(raw)
    experiment = raw.get("experiment") if isinstance(raw.get("experiment"), dict) else {}

    settings = {
        "num_simulations": params.num_simulations,
        "c_puct": params.c_puct,
        "gamma": params.gamma,
        "max_rollout_steps": params.max_rollout_steps,
        "expected_decision_time": params.expected_decision_time,
        "goal_rollout_epsilon": params.goal_rollout_epsilon,
    }
    for key, default in _EXPERIMENT_TOGGLES.items():
        settings[key] = bool(experiment.get(key, planner.get(key, default)))
    return settings


def experiment_dict(path: Path | str | None = None) -> dict[str, Any]:
    """``experiment`` block: episode counts, sweeps, and research toggles."""
    path = path or test_grid_path()
    raw = load_json(path)
    section = raw.get("experiment") if isinstance(raw.get("experiment"), dict) else {}
    planner = planner_dict(path)
    result = {
        "episodes": int(section.get("episodes", 50)),
        "actual_decision_delay": float(
            section.get("actual_decision_delay", planner["expected_decision_time"])
        ),
        "delays": tuple(float(x) for x in section.get("delays", (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0))),
        "budgets": tuple(int(x) for x in section.get("budgets", (50, 100, 250, 500, 1000, 2000))),
        "c_values": tuple(
            float(x)
            for x in section.get(
                "c_values",
                (1.4, 20.0, 50.0, 90.0, 120.0, 150.0, 200.0, 220.0, 250.0, 280.0, 300.0),
            )
        ),
        "gamma_values": tuple(
            float(x) for x in section.get("gamma_values", (0.85, 0.9, 0.95, 0.98, 0.99, 1.0))
        ),
    }
    for key, default in _EXPERIMENT_TOGGLES.items():
        result[key] = bool(section.get(key, default))
    return result


def build_mdp(params: GridParams | None = None) -> GridWorld:
    p = params or load_params()
    return GridWorld(
        rows=p.rows,
        cols=p.cols,
        start=p.start,
        goals=list(p.goals),
        walls=set(p.walls),
        special=p.special,
        step_reward=p.step_reward,
        default_effect=p.default_effect,
        fuel_per_step=p.fuel_per_step,
        alpha=p.alpha,
        beta=p.beta,
    )
