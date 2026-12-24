"""Plot acceptance-gate and diagnostic counts from raw-motion QC.

Acceptance gates determine validity; diagnostics marked ``observe`` are
reported separately and do not invalidate extraction.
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

from utils.felt_paths import OUTPUT_DIR  # noqa: E402

DEFAULT_QC_DIR = OUTPUT_DIR / "qc" / "raw_motion_report"
DEFAULT_COUNTS = DEFAULT_QC_DIR / "raw_extraction_qc_counts.csv"
DEFAULT_OUTPUT = DEFAULT_QC_DIR / "raw_extraction_qc_overview.png"

REQUIRED_COLUMNS = {
    "scope", "group", "metric_class", "metric", "unit", "count", "status",
}
DIAGNOSTIC_LABELS = {
    "face_score_below_threshold": "FaceScore below threshold",
    "identity_label_fragmentation": "Identity-label fragmentation",
    "metadata_decoded_frame_disagreement": "Metadata/decoded disagreement",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=DEFAULT_COUNTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def validate_counts(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the QC count table."""
    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"QC counts are missing columns: {missing}")
    normalized = data.copy()
    normalized["count"] = pd.to_numeric(normalized["count"], errors="raise")
    if (normalized["count"] < 0).any():
        raise ValueError("QC counts must be nonnegative")
    return normalized


def gate_status_counts(data: pd.DataFrame) -> pd.Series:
    """Count overall gate rows by pass/fail status."""
    gates = data.loc[
        data["scope"].eq("overall") & data["metric_class"].eq("gate")
    ]
    if gates.empty:
        raise ValueError("No overall acceptance-gate rows found")
    return gates["status"].value_counts().reindex(["pass", "fail"], fill_value=0)


def overall_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    """Return overall diagnostic rows in deterministic display order."""
    diagnostics = data.loc[
        data["scope"].eq("overall") & data["metric_class"].eq("diagnostic")
    ].copy()
    if diagnostics.empty:
        raise ValueError("No overall diagnostic rows found")
    diagnostics["label"] = diagnostics["metric"].map(DIAGNOSTIC_LABELS)
    diagnostics["label"] = diagnostics["label"].fillna(
        diagnostics["metric"].str.replace("_", " ").str.capitalize()
    )
    diagnostics["display_label"] = (
        diagnostics["label"] + " (" + diagnostics["unit"] + ")"
    )
    return diagnostics.sort_values(
        ["metric", "unit"], kind="stable", ignore_index=True
    )


def actor_file_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    """Pivot actor-level file diagnostics for the comparison panel."""
    selected = data.loc[
        data["scope"].eq("actor")
        & data["metric_class"].eq("diagnostic")
        & data["unit"].eq("files")
        & data["metric"].isin(
            ["identity_label_fragmentation", "metadata_decoded_frame_disagreement"]
        )
    ]
    if selected.empty:
        raise ValueError("No actor-level file diagnostics found")
    pivot = selected.pivot(index="group", columns="metric", values="count").fillna(0)
    return pivot.sort_index()


def create_figure(data: pd.DataFrame) -> plt.Figure:
    """Create the complete raw-extraction QC overview."""
    gate_counts = gate_status_counts(data)
    diagnostics = overall_diagnostics(data)
    actor_counts = actor_file_diagnostics(data)

    figure = plt.figure(figsize=(16, 11))
    grid = figure.add_gridspec(
        2, 2, height_ratios=(0.8, 1.65), hspace=0.38, wspace=0.35
    )
    gate_axis = figure.add_subplot(grid[0, 0])
    diagnostic_axis = figure.add_subplot(grid[0, 1])
    actor_axis = figure.add_subplot(grid[1, :])

    statuses = ["Passed", "Failed"]
    values = [int(gate_counts["pass"]), int(gate_counts["fail"])]
    gate_axis.barh(statuses, values, color=["#3b8f6b", "#c34f4f"], height=0.56)
    for position, value in enumerate(values):
        gate_axis.text(value + 0.35, position, f"{value}", va="center", fontsize=11)
    gate_axis.set_xlim(0, max(values + [1]) * 1.15)
    gate_axis.set_xlabel("Metric/unit checks")
    gate_axis.set_title("Acceptance gates", loc="left", fontweight="bold")
    gate_axis.grid(axis="x", color="#d6dde2", linewidth=0.6)
    gate_axis.set_axisbelow(True)

    y_positions = np.arange(len(diagnostics))
    diagnostic_axis.barh(
        y_positions, diagnostics["count"], color="#d18b35", height=0.58
    )
    diagnostic_axis.set_yticks(y_positions, diagnostics["display_label"])
    diagnostic_axis.invert_yaxis()
    for position, value in zip(y_positions, diagnostics["count"], strict=True):
        diagnostic_axis.annotate(
            f"{int(value):,}", xy=(value, position),
            xytext=(4, 0), textcoords="offset points", va="center",
        )
    diagnostic_axis.set_xlim(0, max(float(diagnostics["count"].max()) * 1.18, 1))
    diagnostic_axis.set_xlabel("Observed count")
    diagnostic_axis.set_title("Non-gating diagnostics", loc="left", fontweight="bold")
    diagnostic_axis.grid(axis="x", color="#d6dde2", linewidth=0.6)
    diagnostic_axis.set_axisbelow(True)

    actors = actor_counts.index.tolist()
    x_positions = np.arange(len(actors))
    width = 0.38
    actor_axis.bar(
        x_positions - width / 2,
        actor_counts["identity_label_fragmentation"].to_numpy(),
        width,
        label="Identity-label fragmentation",
        color="#4f81a8",
    )
    actor_axis.bar(
        x_positions + width / 2,
        actor_counts["metadata_decoded_frame_disagreement"].to_numpy(),
        width,
        label="Metadata/decoded disagreement",
        color="#d18b35",
    )
    actor_axis.set_xticks(x_positions, actors, rotation=45, ha="right")
    actor_axis.set_ylabel("Affected files")
    actor_axis.set_xlabel("Actor")
    actor_axis.set_title("Non-gating diagnostics by actor", loc="left", fontweight="bold")
    actor_axis.grid(axis="y", color="#d6dde2", linewidth=0.6)
    actor_axis.set_axisbelow(True)
    actor_axis.legend(frameon=False, ncols=2, loc="upper left")

    figure.suptitle(
        "Raw-motion extraction quality control", fontsize=18, fontweight="bold", y=0.985
    )
    figure.text(
        0.5,
        0.955,
        "Acceptance gates determine validity; diagnostics marked observe are reported but do not invalidate extraction.",
        ha="center",
        va="top",
        fontsize=10,
        color="#44515a",
    )
    figure.subplots_adjust(left=0.12, right=0.97, bottom=0.10, top=0.90)
    return figure


def main() -> int:
    args = parse_args()
    if not args.counts.is_file():
        print(f"QC count file does not exist: {args.counts}", file=sys.stderr)
        return 2
    if args.dpi < 72:
        print("--dpi must be at least 72", file=sys.stderr)
        return 2
    try:
        data = validate_counts(pd.read_csv(args.counts))
        figure = create_figure(data)
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        print(f"Could not build QC overview: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved QC overview: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
