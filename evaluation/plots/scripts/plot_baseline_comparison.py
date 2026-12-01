"""Figure 2. Five agents on the configured grid (recomputed each run)."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PLOTS_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(PLOTS_ROOT))

import matplotlib.pyplot as plt

from plot_config import EPISODES, SIMULATIONS
from modules.experiments import run_agent_comparison
from modules.style import (
    AGENT_COLOR,
    AGENT_LABEL,
    HIGHLIGHT_AGENT,
    apply_style,
    light_grid,
    mean_ci,
    number,
    panel_letter,
    require_full_grid,
    save_figure,
)

# =============================================================================
# Configuration
# =============================================================================
OUTPUT_NAME = "02_baseline_comparison"
FIGSIZE = (7.8, 3.55)
FONT_SIZE = 9
LABEL_SIZE = 9
TICK_SIZE = 8
LEGEND_SIZE = 8
DPI = 300

AGENT_ORDER = ["random", "greedy", "deadline_greedy", "mcts_no_delay", "time_aware"]
COLORS = AGENT_COLOR
LABELS = AGENT_LABEL
HIGHLIGHT = HIGHLIGHT_AGENT
HIGHLIGHT_EDGE = "#111111"
HIGHLIGHT_LINEWIDTH = 1.15
BAR_HEIGHT = 0.68
ERROR_COLOR = "#222222"

PANELS = (
    ("a", "total_reward", "Mean total reward"),
    ("b", "on_time_proportion", "Mean goal success rate"),
    ("c", "total_goal_payoff", "Mean total goal payoff"),
)
X_LIMITS = ((None, None), (None, None), (None, None))
SHOW_CONFIDENCE_INTERVALS = True
SHOW_TITLE = False
TITLE = ""
SHOW_VALUES = False
VALUE_FORMATS = ("{:.0f}", "{:.2f}", "{:.0f}")
SHOW_GRID = True
EXPECTED_EPISODES = EPISODES
# =============================================================================


def _summarize(rows, agent, field):
    chosen = [number(row[field]) for row in rows if row["agent"] == agent]
    return mean_ci(chosen)


def main():
    apply_style(FONT_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE)
    rows = run_agent_comparison(episodes=EXPECTED_EPISODES, sims=SIMULATIONS)
    require_full_grid(rows, EXPECTED_EPISODES)
    missing = [agent for agent in AGENT_ORDER if not any(row["agent"] == agent for row in rows)]
    if missing:
        raise SystemExit(f"Missing agents after recomputation: {missing}")

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharey=True, constrained_layout=True)
    positions = list(range(len(AGENT_ORDER)))
    for ax, (letter, field, xlabel), xlim, fmt in zip(axes, PANELS, X_LIMITS, VALUE_FORMATS):
        means, lows, highs, colors, edges, widths = [], [], [], [], [], []
        for agent in AGENT_ORDER:
            mean, low, high, n = _summarize(rows, agent, field)
            if n != EXPECTED_EPISODES:
                raise SystemExit(f"{agent} has {n} episodes for {field}, expected {EXPECTED_EPISODES}")
            means.append(mean)
            lows.append(0.0 if low != low else max(0.0, mean - low))
            highs.append(0.0 if high != high else max(0.0, high - mean))
            colors.append(COLORS[agent])
            edges.append(HIGHLIGHT_EDGE if agent == HIGHLIGHT else colors[-1])
            widths.append(HIGHLIGHT_LINEWIDTH if agent == HIGHLIGHT else 0.4)
        xerr = [lows, highs] if SHOW_CONFIDENCE_INTERVALS else None
        ax.barh(
            positions, means, color=colors, height=BAR_HEIGHT, xerr=xerr,
            capsize=2, ecolor=ERROR_COLOR, edgecolor=edges, linewidth=widths, zorder=2,
        )
        if SHOW_VALUES:
            for position, mean in zip(positions, means):
                ax.text(mean, position, "  " + fmt.format(mean), va="center", ha="left", fontsize=TICK_SIZE)
        ax.set_xlabel(xlabel)
        if xlim[0] is not None or xlim[1] is not None:
            ax.set_xlim(xlim)
        if SHOW_GRID:
            light_grid(ax, "x")
        panel_letter(ax, letter)
        if SHOW_TITLE and TITLE:
            ax.set_title(TITLE)
    axes[0].set_yticks(positions, [LABELS[agent] for agent in AGENT_ORDER])
    axes[0].invert_yaxis()
    save_figure(fig, OUTPUT_NAME, DPI)


if __name__ == "__main__":
    main()
