"""Figure 9. Mean total return of each ablation variant.

Bars are the mean return of each planner, not the difference from the full
planner. The full planner is included and outlined.

Run from the repository root:
    python report_plots/scripts/plot_ablation_return.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PLOTS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLOTS_ROOT))

import matplotlib.pyplot as plt

from plot_config import EPISODES, SIMULATIONS
from modules.experiments import run_ablation
from modules.style import TIME_AWARE, apply_style, light_grid, mean_ci, number, require_full_grid, save_figure

# =============================================================================
# Configuration
# =============================================================================
OUTPUT_NAME = "09_ablation_return"
FIGSIZE = (5.6, 3.4)
FONT_SIZE = 9
LABEL_SIZE = 9
TICK_SIZE = 8
LEGEND_SIZE = 8
DPI = 300

# Display order, top to bottom. Names are the configuration field in the CSV.
VARIANTS = [
    ("full", "Full planner"),
    ("random_rollout", "Random rollouts"),
    ("no_reachability_filter", "No reachability filter"),
    ("no_vehicle_bias", "No vehicle rollout bias"),
    ("no_decision_delay", "No decision-time model"),
]
FULL_NAME = "full"
BAR_COLOR = "#8DA9C4"
FULL_COLOR = TIME_AWARE
FULL_EDGE = "#111111"
FULL_LINEWIDTH = 1.15
BAR_HEIGHT = 0.66
ERROR_COLOR = "#222222"
X_LABEL = "Mean total reward"
X_LIMIT = (None, None)
SHOW_CONFIDENCE_INTERVALS = True
SHOW_TITLE = False
TITLE = ""
SHOW_VALUES = False
VALUE_FORMAT = "{:.1f}"
SHOW_GRID = True
EXPECTED_EPISODES = EPISODES
# =============================================================================

def _rows_for(rows, configuration):
    chosen = [row for row in rows if row["configuration"] == configuration]
    if len(chosen) != EXPECTED_EPISODES:
        raise SystemExit(f"{configuration} has {len(chosen)} episodes, expected {EXPECTED_EPISODES}")
    return chosen

def main():
    apply_style(FONT_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE)
    rows = run_ablation(episodes=EXPECTED_EPISODES, sims=SIMULATIONS)
    require_full_grid(rows, EXPECTED_EPISODES)

    positions = list(range(len(VARIANTS)))
    labels = [label for _, label in VARIANTS]
    means, lows, highs, colors, edges, widths = [], [], [], [], [], []
    print("mean total reward:")
    for key, label in VARIANTS:
        sample = [number(row["total_reward"]) for row in _rows_for(rows, key)]
        mean, low, high, n = mean_ci(sample)
        print(f"  {label}: {mean:.2f} [{low:.2f}, {high:.2f}] n={n}")
        means.append(mean)
        lows.append(0.0 if low != low else max(0.0, mean - low))
        highs.append(0.0 if high != high else max(0.0, high - mean))
        is_full = key == FULL_NAME
        colors.append(FULL_COLOR if is_full else BAR_COLOR)
        edges.append(FULL_EDGE if is_full else BAR_COLOR)
        widths.append(FULL_LINEWIDTH if is_full else 0.4)

    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
    xerr = [lows, highs] if SHOW_CONFIDENCE_INTERVALS else None
    ax.barh(
        positions, means, color=colors, height=BAR_HEIGHT, xerr=xerr,
        capsize=2, ecolor=ERROR_COLOR, edgecolor=edges, linewidth=widths, zorder=2,
    )
    if SHOW_VALUES:
        for position, mean in zip(positions, means):
            ax.text(mean, position, "  " + VALUE_FORMAT.format(mean), va="center", ha="left", fontsize=TICK_SIZE)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel(X_LABEL)
    ax.axvline(0, color="#222222", linewidth=0.6, zorder=1)
    if X_LIMIT[0] is not None or X_LIMIT[1] is not None:
        ax.set_xlim(X_LIMIT)
    if SHOW_GRID:
        light_grid(ax, "x")
    if SHOW_TITLE and TITLE:
        ax.set_title(TITLE)
    save_figure(fig, OUTPUT_NAME, DPI)

if __name__ == "__main__":
    main()
