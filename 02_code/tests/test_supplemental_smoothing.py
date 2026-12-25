"""Checks for aggregation, coverage and applied versus estimated cutoffs."""

import json
from pathlib import Path

import pandas as pd
import pytest
from utils.challis_smoothing import (
    ACTION_UNIT_COLUMNS,
    BLENDSHAPE_COLUMNS,
    GEOMETRIC_COLUMN_GROUPS,
    median_summary,
)
from utils.supplemental_smoothing import cutoff_table, smoothing_tables

MASTER = Path(__file__).resolve().parents[1] / "config" / "master_cutoffs_v2.json"
BOUNDED = {"action_unit": ACTION_UNIT_COLUMNS, "blendshape": BLENDSHAPE_COLUMNS}


@pytest.fixture
def reports(tmp_path):
    master = json.loads(MASTER.read_text(encoding="utf-8"))
    # Simulate an older applied cutoff distinct from every estimate below.
    master["geometric_cutoffs_hz"]["face_mesh"] = 3.75
    trials = pd.DataFrame(
        {
            "stem": ["a", "b", "c"],
            "channel": ["speech", "speech", "song"],
            "frames": [40, 50, 120],
        }
    )
    smoothing = tmp_path / "challis_smoothing"
    smoothing.mkdir()
    validation = []
    for family, columns in (GEOMETRIC_COLUMN_GROUPS | BOUNDED).items():
        for trial, r in zip(trials.itertuples(), (0.7, 0.9, 0.5)):
            validation.append(
                {
                    "family": family,
                    "stem": trial.stem,
                    "vocal_channel": trial.channel,
                    "column_count": len(columns),
                    "correlation_median": r,
                    "nrmse_median": 0.2,
                    "cutoff_hz": master["geometric_cutoffs_hz"].get(family, "independent"),
                    "first_difference_rms_ratio_median": 0.4,
                    "variance_ratio_median": 1.1,
                    "peak_to_peak_ratio_median": 0.86,
                    "high_frequency_power_ratio_median": 0.5,
                }
            )
    pd.DataFrame(validation).to_csv(smoothing / "smoothing_validation.csv", index=False)
    clips = [
        {
            "family": family,
            "column": column,
            "file_count": 3,
            "affected_file_count": 1,
            "value_count": 210,
            "below_zero_count": 2,
            "above_one_count": 1,
            "clipped_count": 3,
            "maximum_undershoot": 0.01,
            "maximum_overshoot": 0.02,
        }
        for family, columns in BOUNDED.items()
        for column in columns
    ]
    pd.DataFrame(clips).to_csv(smoothing / "clipping_summary.csv", index=False)
    folder = tmp_path / "cutoff_estimation"
    folder.mkdir()
    keys = {group: group for group in GEOMETRIC_COLUMN_GROUPS}
    keys.update({col: fam for fam, cols in BOUNDED.items() for col in cols})
    summary = []
    split = []
    for key, family in keys.items():
        # Trial estimates of 4, 5 and 6 Hz differ from the applied master.
        for channel, values in [("all", [4, 5, 6]), ("song", [6]), ("speech", [4, 5])]:
            row = {
                "pool_key": key,
                "family": family,
                "invalid_video_count": 0,
                "video_count": len(values),
                "valid_video_count": len(values),
                **median_summary(values),
            }
            if channel == "all":
                summary.append(row)
            else:
                split.append({**row, "stratifier": "vocal_channel", "stratum": channel})
    pd.DataFrame(summary).to_csv(folder / "cutoff_summary.csv", index=False)
    pd.DataFrame(split).to_csv(folder / "cutoff_stratified_summary.csv", index=False)
    return tmp_path, trials, master


def test_equal_trial_weight_and_clip_counts(reports):
    validation, clipping = smoothing_tables(*reports)
    assert validation.shape == (24, 10)
    mesh = validation[validation.family == "face_mesh"]
    assert mesh.channel.tolist() == ["all", "speech", "song"]
    assert mesh.trials.tolist() == [3, 2, 1]
    assert mesh.correlation.tolist() == pytest.approx([0.7, 0.8, 0.5])
    assert clipping.set_index("family").loc["action_unit", "clipped"] == 60
    assert clipping["values"].sum() == 210 * 72


def test_estimates_do_not_replace_released_cutoffs(reports):
    qc, trials, master = reports
    result = cutoff_table(qc / "cutoff_estimation", trials, master)
    assert result.shape == (234, 13)
    mesh = result[result.pool_key == "face_mesh"]
    assert mesh.channel.tolist() == ["all", "speech", "song"]
    assert mesh.applied.tolist() == [3.75] * 3
    assert mesh["median"].tolist() == [5, 4.5, 6]


@pytest.mark.parametrize(
    "name, column, invalid",
    [
        ("smoothing_validation", "stem", "b"),
        ("smoothing_validation", "vocal_channel", "song"),
        ("smoothing_validation", "correlation_median", 1.2),
        ("smoothing_validation", "cutoff_hz", 5),
        ("clipping_summary", "clipped_count", 0),
        ("clipping_summary", "value_count", 209),
    ],
)
def test_invalid_smoothing_evidence(reports, name, column, invalid):
    path = reports[0] / "challis_smoothing" / f"{name}.csv"
    data = pd.read_csv(path)
    data.loc[0, column] = invalid
    data.to_csv(path, index=False)
    with pytest.raises(ValueError):
        smoothing_tables(*reports)


@pytest.mark.parametrize(
    "column, invalid",
    [
        ("stratum", "speech"),
        ("video_count", 2),
        ("valid_video_count", 0),
        ("iqr", 1),
        ("q1", 7),
    ],
)
def test_invalid_cutoff_evidence(reports, column, invalid):
    qc, trials, master = reports
    folder = qc / "cutoff_estimation"
    path = folder / "cutoff_stratified_summary.csv"
    data = pd.read_csv(path)
    data.loc[0, column] = invalid
    data.to_csv(path, index=False)
    with pytest.raises(ValueError):
        cutoff_table(folder, trials, master)
