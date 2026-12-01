"""Sweep the discount factor gamma on the configured grid and write one plot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PLOTS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLOTS_ROOT))

import matplotlib.pyplot as plt

from plot_config import EPISODES, SIMULATIONS
from modules.experiments import GAMMA_VALUES as DEFAULT_GAMMA_VALUES
from modules.experiments import run_gamma
from modules.style import TIME_AWARE, apply_style, light_grid, mean_ci, number, panel_letter, save_figure
from time_aware_mcts.mdp.config import experiment_dict, planner_dict, test_grid_path

# =============================================================================
# Configuration
# =============================================================================
GAMMA_VALUES = DEFAULT_GAMMA_VALUES
CONFIGURED_GAMMA = float(planner_dict(test_grid_path())["gamma"])
DECISION_DELAY = float(experiment_dict(test_grid_path())["actual_decision_delay"])
OUTPUT_NAME = "11_gamma"
FIGSIZE = (7.6, 3.35)
FONT_SIZE = 9
LABEL_SIZE = 9
TICK_SIZE = 8
LEGEND_SIZE = 8
DPI = 300

COLOR = TIME_AWARE
BAND_ALPHA = 0.18
MARKER = "o"
MARKER_SIZE = 4.5
LINE_WIDTH = 1.2
X_LABEL = r"Discount factor $\gamma$"
PANELS = (
    ("a", "total_reward", "Mean total reward"),
    ("b", "on_time_proportion", "Mean goal success rate"),
    ("c", "total_goal_payoff", "Mean total goal payoff"),
)
Y_LIMITS = ((None, None), (None, None), (None, None))
SHOW_CONFIDENCE_INTERVALS = True
SHOW_TITLE = False
TITLE = ""
SHOW_VALUES = False
VALUE_FORMAT = "{:.1f}"
SHOW_GRID = True
# =============================================================================


def _tick(value: float) -> str:
    return f"{value:g}"


def plot(rows) -> None:
    apply_style(FONT_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE)
    values = sorted({number(row["factor_gamma"]) for row in rows})
    if not values:
        raise SystemExit("No gamma values were produced.")
    counts = [sum(1 for row in rows if number(row["factor_gamma"]) == value) for value in values]
    if len(set(counts)) != 1:
        raise SystemExit(f"Episode counts differ across gamma values: {dict(zip(values, counts))}")
    print("gamma values:", ", ".join(_tick(value) for value in values))
    print(f"{counts[0]} episodes each")

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=True)
    for ax, (letter, field, ylabel), ylim in zip(axes, PANELS, Y_LIMITS):
        means, lows, highs = [], [], []
        for value in values:
            sample = [number(row[field]) for row in rows if number(row["factor_gamma"]) == value]
            mean, low, high, _n = mean_ci(sample)
            means.append(mean)
            lows.append(low)
            highs.append(high)
        ax.plot(values, means, color=COLOR, marker=MARKER, markersize=MARKER_SIZE, linewidth=LINE_WIDTH, zorder=2)
        if SHOW_CONFIDENCE_INTERVALS:
            ax.fill_between(values, lows, highs, color=COLOR, alpha=BAND_ALPHA, linewidth=0, zorder=1)
        if CONFIGURED_GAMMA in values:
            index = values.index(CONFIGURED_GAMMA)
            ax.scatter(
                [CONFIGURED_GAMMA], [means[index]],
                s=MARKER_SIZE**2 * 1.6, facecolor=COLOR, edgecolor="#111111", linewidth=0.9, zorder=3,
            )
            ax.axvline(CONFIGURED_GAMMA, color="#111111", linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
        if SHOW_VALUES:
            for value, mean in zip(values, means):
                ax.annotate(
                    VALUE_FORMAT.format(mean), (value, mean),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=TICK_SIZE,
                )
        ax.set_xticks(list(values), [_tick(value) for value in values])
        ax.set_xlabel(X_LABEL)
        ax.set_ylabel(ylabel)
        if ylim[0] is not None or ylim[1] is not None:
            ax.set_ylim(ylim)
        if SHOW_GRID:
            light_grid(ax, "both")
        panel_letter(ax, letter)
        if SHOW_TITLE and TITLE:
            ax.set_title(TITLE)
    save_figure(fig, OUTPUT_NAME, DPI)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep gamma on the test grid and plot the result.")
    parser.add_argument("--values", type=float, nargs="+", default=list(GAMMA_VALUES))
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--sims", type=int, default=SIMULATIONS)
    args = parser.parse_args()
    values = tuple(sorted(set(args.values)))
    rows = run_gamma(
        values=values,
        episodes=args.episodes,
        sims=args.sims,
        decision_delay=DECISION_DELAY,
    )
    plot(rows)


if __name__ == "__main__":
    main()
