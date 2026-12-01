"""Figure 6. Wall-clock planning time against the simulation budget.

Median and 95th percentile are action-level statistics. They are stored in the
evaluation summary because the episode CSV does not keep every action time.
The mean is the mean of per-episode mean action times and has a 95% interval.
This time is not the simulated human decision delay and is not added to the clock.

Run from the repository root:
    python report_plots/scripts/plot_planning_time.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PLOTS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLOTS_ROOT))

import matplotlib.pyplot as plt

from plot_config import EPISODES
from modules.experiments import run_budget
from modules.style import (
    TIME_AWARE,
    apply_style,
    light_grid,
    mean_ci,
    number,
    panel_letter,
    quantile,
    save_figure,
)

# =============================================================================
# Configuration
# =============================================================================
OUTPUT_NAME = "06_planning_time"
FIGSIZE = (7.4, 3.35)
FONT_SIZE = 9
LABEL_SIZE = 9
TICK_SIZE = 8
LEGEND_SIZE = 7.5
DPI = 300

MEAN_COLOR = TIME_AWARE
MEDIAN_COLOR = "#E69F00"
P95_COLOR = "#D55E00"
MEAN_LABEL = "Mean per action"
MEDIAN_LABEL = "Median of actions"
P95_LABEL = "95th percentile of actions"
X_LABEL = "Simulations per decision"
Y_LABEL_TIME = "Wall-clock planning time (s)"
Y_LABEL_REWARD = "Mean total reward"
X_LABEL_TIME = "Median planning time (s)"
X_SCALE = "log"
SHOW_CONFIDENCE_INTERVALS = True
SHOW_QUALITY_PANEL = True
SHOW_TITLE = False
TITLE = ""
SHOW_VALUES = False
SHOW_GRID = True
SHOW_NOTE = True
NOTE = "Planning time is not added to the environment clock."
EXPECTED_EPISODES = EPISODES
# =============================================================================

def main():
    apply_style(FONT_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE)
    rows = run_budget(episodes=EXPECTED_EPISODES)
    budgets = sorted({int(number(row["factor_num_simulations"])) for row in rows})
    if not budgets:
        raise SystemExit("No budget episodes were produced.")
    print("budgets:", ", ".join(str(budget) for budget in budgets))

    means, lows, highs, medians, tails = [], [], [], [], []
    reward_means, reward_low, reward_high = [], [], []
    for budget in budgets:
        sample = [row for row in rows if int(number(row["factor_num_simulations"])) == budget]
        if len(sample) != EXPECTED_EPISODES:
            raise SystemExit(f"{budget} sims has {len(sample)} episodes, expected {EXPECTED_EPISODES}")
        mean, low, high, _n = mean_ci([number(row["mean_planning_time"]) for row in sample])
        action_times = [t for row in sample for t in row["planning_times"]]
        means.append(mean)
        lows.append(low)
        highs.append(high)
        medians.append(quantile(action_times, 0.5))
        tails.append(quantile(action_times, 0.95))
        r_mean, r_low, r_high, _n = mean_ci([number(row["total_reward"]) for row in sample])
        reward_means.append(r_mean)
        reward_low.append(r_low)
        reward_high.append(r_high)

    fig, axes = plt.subplots(1, 2 if SHOW_QUALITY_PANEL else 1, figsize=FIGSIZE, constrained_layout=True)
    if not SHOW_QUALITY_PANEL:
        axes = [axes]
    ax = axes[0]
    ax.plot(budgets, means, color=MEAN_COLOR, marker="o", markersize=4.5, linewidth=1.2, label=MEAN_LABEL)
    if SHOW_CONFIDENCE_INTERVALS:
        ax.fill_between(budgets, lows, highs, color=MEAN_COLOR, alpha=0.18, linewidth=0)
    ax.plot(budgets, medians, color=MEDIAN_COLOR, marker="s", markersize=4.2, linewidth=1.1, label=MEDIAN_LABEL)
    ax.plot(budgets, tails, color=P95_COLOR, marker="^", markersize=4.5, linewidth=1.1, label=P95_LABEL)
    ax.set_xscale(X_SCALE)
    ax.set_xticks(budgets, [str(budget) for budget in budgets])
    ax.minorticks_off()
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL_TIME)
    if SHOW_GRID:
        light_grid(ax, "both")
    ax.legend(frameon=False, loc="upper left")
    panel_letter(ax, "a")
    if SHOW_TITLE and TITLE:
        ax.set_title(TITLE)

    if SHOW_QUALITY_PANEL:
        reward = axes[1]
        reward.plot(medians, reward_means, color=MEAN_COLOR, marker="o", markersize=4.5, linewidth=1.2)
        if SHOW_CONFIDENCE_INTERVALS:
            reward.fill_between(medians, reward_low, reward_high, color=MEAN_COLOR, alpha=0.18, linewidth=0)
        if SHOW_VALUES:
            for budget, x, y in zip(budgets, medians, reward_means):
                reward.annotate(str(budget), (x, y), textcoords="offset points", xytext=(4, 3), fontsize=TICK_SIZE)
        else:
            for budget, x, y in zip(budgets, medians, reward_means):
                reward.annotate(str(budget), (x, y), textcoords="offset points", xytext=(4, 3), fontsize=TICK_SIZE)
        reward.set_xlabel(X_LABEL_TIME)
        reward.set_ylabel(Y_LABEL_REWARD)
        if SHOW_GRID:
            light_grid(reward, "both")
        panel_letter(reward, "b")
    if SHOW_NOTE:
        fig.text(0.01, -0.02, NOTE, ha="left", va="top", fontsize=TICK_SIZE, color="#444444")
    save_figure(fig, OUTPUT_NAME, DPI)

if __name__ == "__main__":
    main()
