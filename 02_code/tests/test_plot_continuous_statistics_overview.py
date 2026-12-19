from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools.plot_continuous_statistics_overview import (
    box_records,
    create_figure,
    select_statistics,
    split_blendshapes,
)
from tools.qc_raw_motion_continuous_statistics import (
    CONTINUOUS_COLUMNS,
)


def statistics_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scope": "overall",
            "group": "all",
            "metric": CONTINUOUS_COLUMNS,
            "mean": 0.45,
            "p05": 0.05,
            "p25": 0.25,
            "median": 0.5,
            "p75": 0.75,
            "p95": 0.95,
        }
    )


def test_blendshape_panels_cover_all_blendshapes_once() -> None:
    upper, lower = split_blendshapes()

    assert len(upper) + len(lower) == 52
    assert not set(upper) & set(lower)


def test_box_records_use_requested_percentiles() -> None:
    selected = select_statistics(statistics_frame(), "overall", "all")

    record = box_records(selected, ["FaceScore"])[0]

    assert record["whislo"] == 0.05
    assert record["q1"] == 0.25
    assert record["med"] == 0.5
    assert record["q3"] == 0.75
    assert record["whishi"] == 0.95


def test_create_figure_has_six_panels() -> None:
    selected = select_statistics(statistics_frame(), "overall", "all")

    figure = create_figure(selected, "overall: all")

    assert len(figure.axes) == 6
    figure.clear()
