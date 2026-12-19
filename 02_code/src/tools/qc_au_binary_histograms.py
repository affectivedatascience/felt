"""Audit raw-motion action units for binary values and plot their histograms.

By default, this script scans every CSV below the canonical raw-motion output
directory. It writes an exact-value audit, reusable histogram-bin counts, read
errors, and a single 4-by-5 histogram figure containing all 20 action units.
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

from utils.felt_paths import OUTPUT_DIR, RAW_MOTION_DIR

ACTION_UNITS = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
    "AU11", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU24",
    "AU25", "AU26", "AU28", "AU43",
]
DEFAULT_OUTPUT_DIR = OUTPUT_DIR / "qc" / "au_binary_histograms"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-root", type=Path, default=RAW_MOTION_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--limit", type=int, help="Process only the first N CSVs.")
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def empty_audit() -> dict[str, dict[str, int | float | None]]:
    return {
        column: {
            "n_rows": 0,
            "n_finite": 0,
            "n_missing_or_nonfinite": 0,
            "n_zero": 0,
            "n_one": 0,
            "n_other": 0,
            "n_below_zero": 0,
            "n_above_one": 0,
            "min": None,
            "max": None,
        }
        for column in ACTION_UNITS
    }


def update_audit(
    audit: dict[str, dict[str, int | float | None]], frame: pd.DataFrame
) -> None:
    """Update exact-value counts and ranges from one CSV's AU values."""
    for column in ACTION_UNITS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        finite = values[np.isfinite(values)]
        row = audit[column]
        row["n_rows"] += len(values)
        row["n_finite"] += len(finite)
        row["n_missing_or_nonfinite"] += len(values) - len(finite)
        row["n_zero"] += int(np.count_nonzero(finite == 0.0))
        row["n_one"] += int(np.count_nonzero(finite == 1.0))
        row["n_other"] += int(np.count_nonzero((finite != 0.0) & (finite != 1.0)))
        row["n_below_zero"] += int(np.count_nonzero(finite < 0.0))
        row["n_above_one"] += int(np.count_nonzero(finite > 1.0))
        if finite.size:
            value_min = float(finite.min())
            value_max = float(finite.max())
            row["min"] = value_min if row["min"] is None else min(row["min"], value_min)
            row["max"] = value_max if row["max"] is None else max(row["max"], value_max)


def plot_histograms(
    counts: dict[str, np.ndarray], edges: np.ndarray, output_path: Path
) -> None:
    """Plot all AU histograms with a shared 0-to-1 x-axis and log count axis."""
    fig, axes = plt.subplots(4, 5, figsize=(16, 11), sharex=True)
    width = np.diff(edges)
    for column, axis in zip(ACTION_UNITS, axes.flat, strict=True):
        axis.bar(edges[:-1], counts[column], width=width, align="edge", color="#3977a8")
        axis.set_title(column, fontsize=11, fontweight="bold")
        axis.set_xlim(0.0, 1.0)
        axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    for axis in axes[-1, :]:
        axis.set_xlabel("AU score")
    for axis in axes[:, 0]:
        axis.set_ylabel("Frame count (log scale)")
    fig.suptitle("Action-unit distributions across canonical raw-motion CSVs", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if not args.csv_root.is_dir():
        print(f"CSV root does not exist: {args.csv_root}", file=sys.stderr)
        return 2
    if args.bins < 2:
        print("--bins must be at least 2", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("--limit must be at least 1", file=sys.stderr)
        return 2
    if args.progress_every < 1:
        print("--progress-every must be at least 1", file=sys.stderr)
        return 2

    paths = sorted(args.csv_root.rglob("*.csv"))
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        print(f"No CSV files found under: {args.csv_root}", file=sys.stderr)
        return 2

    edges = np.linspace(0.0, 1.0, args.bins + 1)
    histogram_counts = {
        column: np.zeros(args.bins, dtype=np.int64) for column in ACTION_UNITS
    }
    audit = empty_audit()
    errors: list[dict[str, str]] = []
    readable_files = 0

    for index, path in enumerate(paths, start=1):
        try:
            frame = pd.read_csv(path, usecols=ACTION_UNITS)
            update_audit(audit, frame)
            for column in ACTION_UNITS:
                values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
                finite_in_range = values[np.isfinite(values) & (values >= 0) & (values <= 1)]
                histogram_counts[column] += np.histogram(finite_in_range, bins=edges)[0]
            readable_files += 1
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            errors.append(
                {
                    "relative_csv_path": str(path.relative_to(args.csv_root)),
                    "error": str(exc),
                }
            )
        if index % args.progress_every == 0 or index == len(paths):
            print(f"Processed {index}/{len(paths)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    for column in ACTION_UNITS:
        row = {"action_unit": column, **audit[column]}
        row["is_binary_0_or_1"] = bool(row["n_finite"] and row["n_other"] == 0)
        audit_rows.append(row)
    pd.DataFrame(audit_rows).to_csv(
        args.output_dir / "au_binary_audit.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )

    bin_rows = []
    for column in ACTION_UNITS:
        for left, right, count in zip(
            edges[:-1], edges[1:], histogram_counts[column], strict=True
        ):
            bin_rows.append(
                {
                    "action_unit": column,
                    "bin_left": left,
                    "bin_right": right,
                    "frame_count": count,
                }
            )
    pd.DataFrame(bin_rows).to_csv(
        args.output_dir / "au_histogram_counts.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )
    pd.DataFrame(errors, columns=["relative_csv_path", "error"]).to_csv(
        args.output_dir / "au_binary_histogram_errors.csv",
        index=False,
        lineterminator="\n",
    )
    plot_histograms(
        histogram_counts, edges, args.output_dir / "au_histograms.png"
    )

    print(f"CSV files found: {len(paths)}")
    print(f"CSV files summarized: {readable_files}")
    print(f"Read/schema errors: {len(errors)}")
    print(f"Output directory: {args.output_dir}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
