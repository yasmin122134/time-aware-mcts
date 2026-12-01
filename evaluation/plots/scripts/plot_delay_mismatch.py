"""Figure 3. Estimated delay against actual delay on the 10×10 grid.

Run from the repository root:
    python report_plots/scripts/plot_delay_mismatch.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PLOTS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLOTS_ROOT))

import math

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plot_config import EPISODES, SIMULATIONS
from modules.experiments import run_delay_mismatch
from modules.style import apply_style, number, require_full_grid, save_figure

# =============================================================================
# Configuration
# =============================================================================
OUTPUT_NAME = "03_delay_mismatch"
FIGSIZE = (12.6, 4.15)
FONT_SIZE = 9
LABEL_SIZE = 9
TICK_SIZE = 7.5
ANNOTATION_SIZE = 6.2
DPI = 300

PANELS = (
    ("a", "total_reward", "Mean total reward", "{:.0f}"),
    ("b", "on_time_proportion", "Mean goal success rate", "{:.2f}"),
    ("c", "total_goal_payoff", "Mean total goal payoff", "{:.0f}"),
)
X_LABEL = "Estimated decision delay (s)"
Y_LABEL = "Actual decision delay (s)"
COLORMAP = "viridis"
# "upper" puts the smallest actual delay at the top, matching the saved heatmap.
Y_ORIGIN = "upper"
SHOW_VALUES = True
SHOW_DIAGONAL = True
DIAGONAL_COLOR = "#111111"
DIAGONAL_LINEWIDTH = 1.15
SHOW_TITLE = False
TITLE = ""
VALUE_COLOR_DARK = "#111111"
VALUE_COLOR_LIGHT = "#FFFFFF"
EXPECTED_EPISODES = EPISODES
# =============================================================================

def _cell_means(rows):
    grouped = {}
    for row in rows:
        key = (round(number(row["factor_estimated_delay"]), 6), round(number(row["factor_actual_delay"]), 6))
        grouped.setdefault(key, []).append(row)
    means = {}
    for key, sample in grouped.items():
        if len(sample) != EXPECTED_EPISODES:
            raise SystemExit(f"Cell {key} has {len(sample)} episodes, expected {EXPECTED_EPISODES}")
        means[key] = {}
        for _, field, _, _ in PANELS:
            values = [number(item[field]) for item in sample]
            means[key][field] = sum(values) / len(values)
    return means

def main():
    apply_style(FONT_SIZE, LABEL_SIZE, TICK_SIZE, TICK_SIZE)
    rows = run_delay_mismatch(episodes=EXPECTED_EPISODES, sims=SIMULATIONS)
    require_full_grid(rows, EXPECTED_EPISODES)
    means = _cell_means(rows)
    estimates = sorted({key[0] for key in means})
    actuals = sorted({key[1] for key in means})
    if not estimates or not actuals:
        raise SystemExit("No delay cells were produced.")

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=True)
    x_labels = [f"{value:g}" for value in estimates]
    y_labels = [f"{value:g}" for value in actuals]
    for index, (ax, (letter, field, label, fmt)) in enumerate(zip(axes, PANELS)):
        matrix = []
        for actual in actuals:
            matrix.append([means.get((estimated, actual), {}).get(field, math.nan) for estimated in estimates])
        finite = [value for line in matrix for value in line if not math.isnan(value)]
        vmin, vmax = min(finite), max(finite)
        image = ax.imshow(matrix, cmap=COLORMAP, vmin=vmin, vmax=vmax, origin=Y_ORIGIN, aspect="equal")
        ax.set_xticks(range(len(estimates)), x_labels, rotation=45, ha="right")
        ax.set_yticks(range(len(actuals)), y_labels if index == 0 else [])
        ax.set_xlabel(X_LABEL)
        if index == 0:
            ax.set_ylabel(Y_LABEL)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.4)
        span = vmax - vmin
        if SHOW_VALUES:
            for row_index, line in enumerate(matrix):
                for col_index, value in enumerate(line):
                    if math.isnan(value):
                        continue
                    tone = 0.5 if span == 0 else (value - vmin) / span
                    color = VALUE_COLOR_DARK if 0.35 < tone < 0.85 else VALUE_COLOR_LIGHT
                    ax.text(col_index, row_index, fmt.format(value), ha="center", va="center", fontsize=ANNOTATION_SIZE, color=color)
        if SHOW_DIAGONAL:
            for delay in estimates:
                if delay not in actuals:
                    continue
                col_index = estimates.index(delay)
                row_index = actuals.index(delay)
                ax.add_patch(Rectangle(
                    (col_index - 0.5, row_index - 0.5), 1, 1, fill=False,
                    edgecolor=DIAGONAL_COLOR, linewidth=DIAGONAL_LINEWIDTH,
                ))
        # Colorbar is bound to this axes; ticks sit on the left of the bar so the
        # scale stays between the heatmap and the bar (not next to the following panel).
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.ax.yaxis.set_ticks_position("left")
        colorbar.ax.tick_params(length=2, labelsize=TICK_SIZE)
        ax.set_title(f"({letter})  {label}", fontsize=LABEL_SIZE, pad=8)
        if SHOW_TITLE and TITLE:
            ax.text(0.5, 1.14, TITLE, transform=ax.transAxes, ha="center", va="bottom", fontsize=LABEL_SIZE)
    save_figure(fig, OUTPUT_NAME, DPI)

if __name__ == "__main__":
    main()
