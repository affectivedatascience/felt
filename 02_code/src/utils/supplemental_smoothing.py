"""Summarize applied smoothing and independent cutoff estimates for Supplemental 3."""

from pathlib import Path

import numpy as np
import pandas as pd

from utils.challis_smoothing import (
    ACTION_UNIT_COLUMNS,
    BLENDSHAPE_COLUMNS,
    GEOMETRIC_COLUMN_GROUPS,
)

CHANNELS = ("all", "speech", "song")
BOUNDED = {"action_unit": ACTION_UNIT_COLUMNS, "blendshape": BLENDSHAPE_COLUMNS}
FAMILIES = GEOMETRIC_COLUMN_GROUPS | BOUNDED
INDEPENDENT = {column: family for family, cols in BOUNDED.items() for column in cols}
POOLS = {key: key for key in GEOMETRIC_COLUMN_GROUPS} | INDEPENDENT
METRICS = {
    "correlation_median": "correlation",
    "nrmse_median": "nrmse",
    "first_difference_rms_ratio_median": "rms_ratio",
    "variance_ratio_median": "variance_ratio",
    "peak_to_peak_ratio_median": "peak_ratio",
    "high_frequency_power_ratio_median": "high_frequency_ratio",
}


def _check_trials(trials: pd.DataFrame) -> None:
    _counts(trials, ["frames"])
    if (
        trials.stem.isna().any()
        or trials.stem.duplicated().any()
        or set(trials.channel) != set(CHANNELS[1:])
        or not trials.frames.gt(0).all()
    ):
        raise ValueError("Expected unique speech and song trials with positive frame counts.")


def _counts(data: pd.DataFrame, columns: list[str]) -> None:
    values = data[columns].to_numpy(dtype=float)
    if not (np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all()):
        raise ValueError(f"Expected nonnegative integer counts in {columns}.")


def _clipping(folder: Path, trials: pd.DataFrame) -> pd.DataFrame:
    clips = pd.read_csv(folder / "clipping_summary.csv").set_index("column", verify_integrity=True)
    if set(clips.index) != set(INDEPENDENT) or not clips.family.eq(clips.index.map(INDEPENDENT)).all():
        raise ValueError("Clipping summary must cover each AU and blendshape exactly once.")
    _counts(
        clips,
        [
            "file_count",
            "affected_file_count",
            "value_count",
            "below_zero_count",
            "above_one_count",
            "clipped_count",
        ],
    )
    excess = clips[["maximum_undershoot", "maximum_overshoot"]].to_numpy()
    if not (
        clips.file_count.eq(len(trials)).all()
        and clips.value_count.eq(trials.frames.sum()).all()
        and clips.affected_file_count.le(clips.file_count).all()
        and clips.affected_file_count.le(clips.clipped_count).all()
        and clips.affected_file_count.gt(0).eq(clips.clipped_count.gt(0)).all()
        and clips.clipped_count.le(clips.value_count).all()
        and clips.clipped_count.eq(clips.below_zero_count + clips.above_one_count).all()
        and np.isfinite(excess).all()
        and (excess >= 0).all()
    ):
        raise ValueError("Inconsistent clipping summary or trial totals.")

    return clips.groupby("family", as_index=False).agg(
        columns=("file_count", "size"),
        affected_columns=("clipped_count", lambda x: (x > 0).sum()),
        values=("value_count", "sum"),
        below=("below_zero_count", "sum"),
        above=("above_one_count", "sum"),
        clipped=("clipped_count", "sum"),
        undershoot=("maximum_undershoot", "max"),
        overshoot=("maximum_overshoot", "max"),
    )


def smoothing_tables(qc: Path, trials: pd.DataFrame, master: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use equal trial weights when pooling within-trial trajectory medians."""
    _check_trials(trials)
    folder = qc / "challis_smoothing"
    data = pd.read_csv(folder / "smoothing_validation.csv")
    channels = trials.set_index("stem")["channel"]
    widths = {name: len(cols) for name, cols in FAMILIES.items()}
    if (
        len(data) != len(trials) * len(FAMILIES)
        or data.duplicated(["stem", "family"]).any()
        or not data.vocal_channel.eq(data.stem.map(channels)).all()
        or not data.column_count.eq(data.family.map(widths)).all()
    ):
        raise ValueError("Expected one smoothing record per trial and signal family.")
    geometry = data.family.isin(GEOMETRIC_COLUMN_GROUPS)
    applied = data.loc[geometry, "family"].map(master["geometric_cutoffs_hz"])
    if not (
        pd.to_numeric(data.loc[geometry, "cutoff_hz"]).eq(applied).all()
        and data.loc[~geometry, "cutoff_hz"].eq("independent").all()
    ):
        raise ValueError("Smoothing cutoffs disagree with the approved configuration.")
    values = data[list(METRICS)].to_numpy(dtype=float)
    if not (
        np.isfinite(values).all()
        and (np.abs(values[:, 0]) <= 1 + 1e-12).all()
        and (values[:, 1:] >= 0).all()
    ):
        raise ValueError("Invalid correlation, NRMSE or ratio in smoothing validation.")

    records = []
    for channel in CHANNELS:
        group = data if channel == "all" else data[data.vocal_channel == channel]
        for family, width in widths.items():
            rows = group[group.family == family]
            medians = rows[list(METRICS)].median().rename(index=METRICS)
            records.append(
                dict(
                    family=family, channel=channel, trials=len(rows), columns=width, **medians.to_dict()
                )
            )
    return pd.DataFrame(records), _clipping(folder, trials)


def cutoff_table(folder: Path, trials: pd.DataFrame, master: dict) -> pd.DataFrame:
    """Keep fitted summaries separate from the cutoff actually applied to each pool."""
    _check_trials(trials)
    overall = pd.read_csv(folder / "cutoff_summary.csv").assign(channel="all")
    strata = pd.read_csv(folder / "cutoff_stratified_summary.csv")
    channels = strata[strata.stratifier == "vocal_channel"].rename(columns={"stratum": "channel"})
    data = pd.concat([overall, channels], ignore_index=True)
    index = pd.MultiIndex.from_product([POOLS, CHANNELS], names=["pool_key", "channel"])
    keyed = data.set_index(["pool_key", "channel"], verify_integrity=True)
    if len(overall) != len(POOLS) or len(keyed) != len(index) or not index.isin(keyed.index).all():
        raise ValueError("Incomplete cutoff summaries for the signal pools and channels.")
    data = keyed.loc[index].reset_index()
    if not data.family.eq(data.pool_key.map(POOLS)).all():
        raise ValueError("Cutoff pool assigned to the wrong family.")

    applied = master["geometric_cutoffs_hz"] | master["independent_cutoffs_hz"]
    data["applied"] = data.pool_key.map(applied)
    data = data.rename(
        columns={"video_count": "videos", "valid_video_count": "valid", "invalid_video_count": "invalid"}
    )
    _counts(data, ["videos", "valid", "invalid", "count"])
    expected = {"all": len(trials), **trials.channel.value_counts().to_dict()}
    valid = data.pivot(index="pool_key", columns="channel", values="valid")
    if not (
        data.videos.eq(data.channel.map(expected)).all()
        and data.valid.eq(data["count"]).all()
        and data.valid.gt(0).all()
        and (data.valid + data.invalid).eq(data.videos).all()
        and valid["all"].eq(valid.speech + valid.song).all()
    ):
        raise ValueError("Cutoff validity counts do not reconcile.")

    quantiles = ["minimum", "q1", "median", "q3", "maximum"]
    grid = master["estimation"]["candidate_cutoffs_hz"]
    hz = data[quantiles + ["applied"]].to_numpy(dtype=float)
    if not (
        np.isfinite(hz).all()
        and (hz > min(grid)).all()
        and (hz < max(grid)).all()
        and (np.diff(hz[:, :5], axis=1) >= 0).all()
        and np.allclose(data.iqr, data.q3 - data.q1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Invalid cutoff frequency, percentile or IQR.")
    return data[
        ["family", "pool_key", "channel", "applied", "videos", "valid", "invalid", *quantiles, "iqr"]
    ]
