"""Shared style and helpers for the plot scripts."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODULES_DIR = Path(__file__).resolve().parent
PLOTS_ROOT = MODULES_DIR.parent
PROJECT_ROOT = PLOTS_ROOT.parent.parent

for _path in (PROJECT_ROOT, PLOTS_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from plot_config import GRID_FILE, OUTPUT_DIR

_GRID_NAME = GRID_FILE.strip()
GRID_CONFIG = PROJECT_ROOT / "time_aware_mcts" / "configs" / _GRID_NAME
TEST_GRID_LABEL = f"configs/{_GRID_NAME}"
PLOT_OUTPUT_DIR = OUTPUT_DIR

TIME_AWARE = "#0072B2"
NO_DELAY = "#E69F00"
DEADLINE_GREEDY = "#56B4E9"
GREEDY = "#009E73"
RANDOM = "#CC79A7"
NEUTRAL = "#4D4D4D"
REFERENCE = "#000000"
GOAL = "#009E73"
VEHICLE = "#E69F00"
OBSTACLE = "#333333"
GRID_FACE = "#F7F7F7"
GRID_EDGE = "#D0D0D0"

AGENT_COLOR = {
    "random": RANDOM,
    "greedy": GREEDY,
    "deadline_greedy": DEADLINE_GREEDY,
    "mcts_no_delay": NO_DELAY,
    "time_aware": TIME_AWARE,
}
AGENT_LABEL = {
    "random": "Random",
    "greedy": "Greedy",
    "deadline_greedy": "Deadline-aware greedy",
    "mcts_no_delay": r"MCTS, $\hat{d}=0$",
    "time_aware": "Time-aware MCTS",
}
HIGHLIGHT_AGENT = "time_aware"


def apply_style(font_size=9, label_size=9, tick_size=8, legend_size=8):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.labelsize": label_size,
            "axes.titlesize": label_size,
            "xtick.labelsize": tick_size,
            "ytick.labelsize": tick_size,
            "legend.fontsize": legend_size,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#222222",
            "text.color": "#222222",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig, name, dpi=300):
    """Write one PNG into the configured figures directory."""
    PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = PLOT_OUTPUT_DIR / f"{name}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {png_path}")


def panel_letter(ax, letter):
    ax.text(
        -0.08,
        1.06,
        f"({letter})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=plt.rcParams["axes.labelsize"],
    )


def light_grid(ax, axis="y"):
    ax.grid(True, axis=axis, color="#E4E4E4", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def number(value):
    if value is None or value == "":
        return None
    return float(value)


def t_critical_95(df):
    if df <= 0:
        return math.nan
    z = 1.959963984540054
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
    return z + g1 / df + g2 / df**2 + g3 / df**3


def mean_ci(values):
    data = [float(value) for value in values]
    n = len(data)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    mean = statistics.fmean(data)
    if n < 2:
        return mean, math.nan, math.nan, n
    std = statistics.stdev(data)
    half = t_critical_95(n - 1) * std / math.sqrt(n)
    return mean, mean - half, mean + half, n


def quantile(values, q: float) -> float:
    data = sorted(float(value) for value in values)
    if not data:
        return math.nan
    if len(data) == 1:
        return data[0]
    pos = q * (len(data) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return data[lo]
    weight = pos - lo
    return data[lo] * (1.0 - weight) + data[hi] * weight


def test_grid_size():
    spec = json.loads(GRID_CONFIG.read_text(encoding="utf-8"))
    return str(spec["rows"]), str(spec["cols"])


def require_full_grid(rows, expected_n=50):
    if not rows:
        raise SystemExit("The experiment produced no rows.")
    expected_size = test_grid_size()
    grids = {row.get("factor_grid") for row in rows}
    sizes = {(str(row.get("factor_rows")), str(row.get("factor_cols"))) for row in rows}
    counts = {}
    for row in rows:
        key = (row.get("configuration"), row.get("agent"))
        counts[key] = counts.get(key, 0) + 1
    problems = []
    if grids != {TEST_GRID_LABEL}:
        problems.append(f"factor_grid is {sorted(grids)}, expected {TEST_GRID_LABEL}")
    if sizes != {expected_size}:
        problems.append(
            f"grid size is {sorted(sizes)}, expected {expected_size[0]} by {expected_size[1]}"
        )
    short = {key: n for key, n in counts.items() if n != expected_n}
    if short:
        problems.append(f"episode counts are not {expected_n}: {short}")
    if problems:
        raise SystemExit("Computed data does not match the full-grid protocol:\n- " + "\n- ".join(problems))
    print(
        f"checked {len(rows)} rows, {len(counts)} conditions, {expected_n} episodes each, "
        f"{expected_size[0]}×{expected_size[1]} {TEST_GRID_LABEL}"
    )
