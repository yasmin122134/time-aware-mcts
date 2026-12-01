"""Thin launcher for plot scripts.

All world / planner / experiment numbers live in the JSON config under
``time_aware_mcts/configs/`` (see ``GRID_FILE``). Edit that file to change
defaults; edit this file only to choose which plots to run and where PNGs go.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

PLOTS_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = PLOTS_ROOT / "scripts"
FIGURES_DIR = PLOTS_ROOT / "figures"
PROJECT_ROOT = PLOTS_ROOT.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PLOTS_ROOT) not in sys.path:
    sys.path.insert(0, str(PLOTS_ROOT))

# JSON config under time_aware_mcts/configs/ (world + planner + experiment)
GRID_FILE = "grid.json"

# Where every plot script writes its image
OUTPUT_DIR = FIGURES_DIR

from time_aware_mcts.mdp.config import experiment_dict, planner_dict  # noqa: E402

_CONFIG_PATH = PROJECT_ROOT / "time_aware_mcts" / "configs" / GRID_FILE
_PLANNER = planner_dict(_CONFIG_PATH)
_EXPERIMENT = experiment_dict(_CONFIG_PATH)

EPISODES = _EXPERIMENT["episodes"]
SIMULATIONS = _PLANNER["num_simulations"]

# Scripts to run when this file is executed
SCRIPTS = (
    "plot_baseline_comparison.py",
    "plot_delay_mismatch.py",
    "plot_planning_time.py",
    "plot_ablation_return.py",
    "plot_c_puct.py",
    "plot_gamma.py",
)



def main() -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Config: {_CONFIG_PATH}")
    print(f"Figures: {OUTPUT_DIR}")
    print(f"Episodes: {EPISODES}, simulations: {SIMULATIONS}")

    for name in SCRIPTS:
        path = SCRIPTS_DIR / name
        if not path.exists():
            raise SystemExit(f"Missing plot script: {path}")
        print(f"\n=== {name} ===")
        runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
