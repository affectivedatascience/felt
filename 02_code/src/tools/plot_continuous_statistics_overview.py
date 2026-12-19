"""Plot one multi-panel box-chart overview from continuous QC statistics.

The boxes use the precomputed frame-weighted quartiles. Whiskers show the 5th
and 95th percentiles, the center line is the median, and the dot is the mean.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tools.qc_raw_motion_continuous_statistics import (
    ACTION_UNITS,
    BLENDSHAPES,
    EMOTIONS,
)
from utils.felt_paths import OUTPUT_DIR

DEFAULT_QC_DIR = OUTPUT_DIR / "qc" / "raw_motion_report"
DEFAULT_STATISTICS = DEFAULT_QC_DIR / "continuous_value_statistics.csv"
DEFAULT_OUTPUT = DEFAULT_QC_DIR / "continuous_statistics_overview.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, default=DEFAULT_STATISTICS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--scope", choices=("overall", "actor", "vocal_channel"), default="overall"
    )
    parser.add_argument("--group", default="all")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def split_blendshapes() -> tuple[list[str], list[str]]:
    """Split the 52 blendshapes into upper-face and lower-face panels."""
    lower_prefixes = ("jaw", "mouth", "nose")
    lower = [name for name in BLENDSHAPES if name.startswith(lower_prefixes)]
    upper = [name for name in BLENDSHAPES if name not in lower]
    return upper, lower


def select_statistics(data: pd.DataFrame, scope: str, group: str) -> pd.DataFrame:
    """Select and index exactly one requested statistics scope."""
    selected = data.loc[data["scope"].eq(scope) & data["group"].eq(group)].copy()
    if selected.empty:
        available = (
            data.loc[data["scope"].eq(scope), "group"].drop_duplicates().tolist()
        )
        raise ValueError(
            f"No statistics for scope={scope!r}, group={group!r}. "
            f"Available groups: {available}"
        )
    duplicates = selected["metric"].duplicated(keep=False)
    if duplicates.any():
        names = sorted(selected.loc[duplicates, "metric"].astype(str).unique())
        raise ValueError(f"Duplicate metric rows in selected scope: {names}")
    return selected.set_index("metric", drop=False)


def box_records(selected: pd.DataFrame, metrics: list[str]) -> list[dict[str, float]]:
    """Convert percentile rows into Matplotlib precomputed box records."""
    missing = [metric for metric in metrics if metric not in selected.index]
    if missing:
        raise ValueError(f"Selected statistics are missing metrics: {missing}")
    records = []
    for metric in metrics:
        row = selected.loc[metric]
        records.append(
            {
                "label": metric,
                "whislo": float(row["p05"]),
                "q1": float(row["p25"]),
                "med": float(row["median"]),
                "q3": float(row["p75"]),
                "whishi": float(row["p95"]),
                "mean": float(row["mean"]),
                "fliers": [],
            }
        )
    return records


def draw_panel(
    axis: plt.Axes,
    selected: pd.DataFrame,
    metrics: list[str],
    title: str,
    x_label: str,
    *,
    bounded: bool = False,
    tight: bool = False,
) -> None:
    records = box_records(selected, metrics)
    artists = axis.bxp(
        records,
        orientation="horizontal",
        patch_artist=True,
        showfliers=False,
        widths=0.58,
        boxprops={"facecolor": "#8db7d8", "edgecolor": "#285f88", "linewidth": 0.8},
        whiskerprops={"color": "#496a80", "linewidth": 0.8},
        capprops={"color": "#496a80", "linewidth": 0.8},
        medianprops={"color": "#15364c", "linewidth": 1.2},
    )
    del artists
    positions = np.arange(1, len(metrics) + 1)
    means = [record["mean"] for record in records]
    axis.scatter(means, positions, s=12, color="#d97925", zorder=3, label="Mean")
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold")
    axis.set_xlabel(x_label)
    axis.grid(axis="x", color="#d6dde2", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", labelsize=8)
    axis.tick_params(axis="x", labelsize=9)
    if bounded:
        axis.set_xlim(0, 1)
    elif tight:
        low = min(record["whislo"] for record in records)
        high = max(record["whishi"] for record in records)
        padding = max((high - low) * 0.18, 1e-6)
        axis.set_xlim(low - padding, high + padding)


def create_figure(selected: pd.DataFrame, title_suffix: str) -> plt.Figure:
    """Create the complete overview figure for one selected scope."""
    upper_blendshapes, lower_blendshapes = split_blendshapes()
    figure = plt.figure(figsize=(20, 24))
    grid = figure.add_gridspec(
        3,
        2,
        height_ratios=(0.55, 1.35, 2.4),
        width_ratios=(1, 1),
    )
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
        figure.add_subplot(grid[2, 0]),
        figure.add_subplot(grid[2, 1]),
    ]
    draw_panel(
        axes[0], selected, ["FaceScore"], "Face detection", "FaceScore",
        tight=True,
    )
    draw_panel(
        axes[1], selected, ["valence", "arousal"], "Affect", "Model estimate"
    )
    draw_panel(
        axes[2], selected, EMOTIONS, "Emotion scores", "Score", bounded=True
    )
    draw_panel(
        axes[3], selected, ACTION_UNITS, "Action units", "Score", bounded=True
    )
    draw_panel(
        axes[4], selected, upper_blendshapes, "Blendshapes: upper face", "Score",
        bounded=True,
    )
    draw_panel(
        axes[5], selected, lower_blendshapes, "Blendshapes: lower face", "Score",
        bounded=True,
    )
    figure.suptitle(
        f"Raw-motion continuous-value overview — {title_suffix}",
        fontsize=18,
        fontweight="bold",
        y=0.992,
    )
    figure.text(
        0.5,
        0.972,
        "Boxes: P25–P75   Line: median   Dot: mean   Whiskers: P05–P95   Frame-weighted",
        ha="center",
        va="top",
        fontsize=10,
        color="#44515a",
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.035,
        top=0.945,
        hspace=0.24,
        wspace=0.20,
    )
    return figure


def main() -> int:
    args = parse_args()
    if not args.statistics.is_file():
        print(f"Statistics file does not exist: {args.statistics}", file=sys.stderr)
        return 2
    if args.dpi < 72:
        print("--dpi must be at least 72", file=sys.stderr)
        return 2
    try:
        data = pd.read_csv(args.statistics)
        selected = select_statistics(data, args.scope, args.group)
        figure = create_figure(selected, f"{args.scope}: {args.group}")
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        print(f"Could not build overview: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved overview: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
