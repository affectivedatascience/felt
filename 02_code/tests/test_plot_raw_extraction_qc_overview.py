from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools.plot_raw_extraction_qc_overview import (  # noqa: E402
    actor_file_diagnostics,
    create_figure,
    gate_status_counts,
    validate_counts,
)


def counts_frame() -> pd.DataFrame:
    rows = [
        ("overall", "all", "gate", "missing_values", "cells", 0, "pass"),
        ("overall", "all", "gate", "duplicate_frames", "files", 0, "pass"),
        (
            "overall", "all", "diagnostic", "identity_label_fragmentation",
            "files", 3, "observe",
        ),
        (
            "overall", "all", "diagnostic",
            "metadata_decoded_frame_disagreement", "files", 2, "observe",
        ),
        (
            "actor", "Actor_01", "diagnostic", "identity_label_fragmentation",
            "files", 3, "observe",
        ),
        (
            "actor", "Actor_01", "diagnostic",
            "metadata_decoded_frame_disagreement", "files", 2, "observe",
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "scope", "group", "metric_class", "metric", "unit", "count", "status",
        ],
    )


def test_gate_status_counts_include_zero_failures() -> None:
    result = gate_status_counts(validate_counts(counts_frame()))

    assert result.to_dict() == {"pass": 2, "fail": 0}


def test_actor_file_diagnostics_pivots_metrics() -> None:
    result = actor_file_diagnostics(validate_counts(counts_frame()))

    assert result.loc["Actor_01", "identity_label_fragmentation"] == 3
    assert result.loc["Actor_01", "metadata_decoded_frame_disagreement"] == 2


def test_create_figure_has_three_panels() -> None:
    figure = create_figure(validate_counts(counts_frame()))

    assert len(figure.axes) == 3
    figure.clear()


def test_small_subset_labels_stay_inside_diagnostic_panel() -> None:
    frame = counts_frame()
    frame["count"] = 0
    figure = create_figure(validate_counts(frame))
    figure.canvas.draw()
    panel = figure.axes[1]

    assert all(label.get_window_extent().x1 <= panel.bbox.x1 for label in panel.texts)
    figure.clear()
