"""Collect the evidence used by Supplemental 3 from one complete FELT run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from tools.create_release_archives import validate_qc_evidence
from tools.qc_raw_motion_continuous_statistics import (
    BOUNDED_COLUMNS,
    METRIC_GROUPS,
    STAT_COLUMNS,
)
from utils.challis_smoothing import GEOMETRIC_COLUMN_GROUPS, load_master_cutoffs
from utils.supplemental_smoothing import cutoff_table, smoothing_tables
from utils.supplemental_tracking import tracking_tables


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def describe(qc: Path, trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Require one and only one frame-weighted result per group and feature."""
    folder = qc / "raw_motion_report"
    table = pd.read_csv(folder / "continuous_value_statistics.csv", float_precision="round_trip")
    expected = {
        "overall": {"all": trials.frames.sum()},
        "actor": trials.groupby("actor").frames.sum().to_dict(),
        "vocal_channel": trials.groupby("channel").frames.sum().to_dict(),
    }
    frames = {(s, k): v for s, groups in expected.items() for k, v in groups.items()}
    keys = ["scope", "group", "metric"]
    index = pd.MultiIndex.from_tuples([(*g, m) for g in frames for m in METRIC_GROUPS])
    obs = table.set_index(keys)
    if not obs.index.is_unique or not obs.index.sort_values().equals(index.sort_values()):
        raise ValueError("Missing, unexpected or duplicate descriptive results")
    counts = [frames[s, g] for s, g in zip(table.scope, table.group)]
    if not (
        table.metric.map(METRIC_GROUPS).eq(table.metric_group).all()
        and table.n_rows.eq(counts).all()
        and table.n_finite.eq(counts).all()
        and (table[["n_missing", "n_infinite"]] == 0).all().all()
        and np.isfinite(table[STAT_COLUMNS].to_numpy()).all()
    ):
        raise ValueError("Descriptive results disagree with trial frame counts or coverage")
    ranges = pd.read_csv(folder / "continuous_value_range_checks.csv")
    limits = ranges.loc[ranges.scope == "overall"]
    if (
        len(limits) != len(BOUNDED_COLUMNS)
        or set(limits.metric) != BOUNDED_COLUMNS
        or not limits.group.eq("all").all()
        or not limits.expected_min.eq(0).all()
        or not limits.expected_max.eq(1).all()
        or not limits.out_of_range_count.eq(0).all()
        or not table.loc[table.metric.isin(BOUNDED_COLUMNS), "min"].ge(0).all()
        or not table.loc[table.metric.isin(BOUNDED_COLUMNS), "max"].le(1).all()
    ):
        raise ValueError("Incomplete or failed score range checks")
    order = ["scope", "group", "metric_group", "metric", *STAT_COLUMNS]
    return {s: table.loc[table.scope == s, order].reset_index(drop=True) for s in expected}


def scan_raw(root: Path, frame_counts: dict[str, int], content_digest: str) -> dict:
    """Check the three bounds absent from the score audit, and fingerprint the inputs.

    Keep memory bounded to one trial. Use the estimator's ordered path + hash
    convention so stale estimates cannot be paired with updated tracking data.
    """
    checks = {"valence": (-1, 1), "arousal": (-1, 1), "gaze_angle": (0, math.pi)}
    bounds = {k: [math.inf, -math.inf, 0] for k in checks}
    digest = hashlib.sha256()
    paths = sorted(root.glob("*/*/*.csv"), key=lambda p: p.relative_to(root).as_posix())
    if {p.relative_to(root).as_posix() for p in paths} != set(frame_counts):
        raise ValueError("Raw files differ from the tracking inventory")
    for path in paths:
        name = path.relative_to(root).as_posix()
        data = path.read_bytes()
        digest.update(f"{name}\0{hashlib.sha256(data).hexdigest()}\n".encode())
        rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        header = next(rows, [])
        if any(header.count(key) != 1 for key in checks):
            raise ValueError(f"Missing or duplicate range-check column in {name}")
        columns = [(key, header.index(key)) for key in checks]
        n = 0
        for n, row in enumerate(rows, 1):
            if len(row) != len(header):
                raise ValueError(f"Unexpected row length at data row {n} in {name}")
            for key, idx in columns:
                value = float(row[idx])
                low, high = checks[key]
                if not math.isfinite(value):
                    raise ValueError(f"{name} contains non-finite {key}")
                limits = bounds[key]
                limits[0] = min(value, limits[0])
                limits[1] = max(value, limits[1])
                limits[2] += int(not low <= value <= high)
        if n != frame_counts[name]:
            raise ValueError(f"Frame count differs from tracking QC for {name}")
    if digest.hexdigest() != content_digest:
        raise ValueError("Cutoff estimates were generated from different raw data")
    return bounds


def gaze_corrections(folder: Path, counts: dict[str, int], manifest: dict) -> list | None:
    """Check the post-filter audit separately from raw gaze and bounded scores."""
    path = folder / "gaze_angle_corrections.csv"
    if "gaze_angle_clipped_count" not in manifest and not path.exists():
        return None  # Older runs did not audit filtered gaze displacement.
    rows = []
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["relative_path", "frame", "preclip_rad", "postclip_rad"]:
            raise ValueError("Unexpected gaze correction audit columns")
        for row in reader:
            name, frame = row["relative_path"], int(row["frame"])
            before, after = float(row["preclip_rad"]), float(row["postclip_rad"])
            if (
                name not in counts
                or not 0 <= frame < counts[name]
                or (name, frame) in seen
                or not math.isfinite(before)
                or before >= 0
                or after != 0
            ):
                raise ValueError(f"Invalid gaze correction for {name} frame {frame}")
            seen.add((name, frame))
            channel, actor, filename = name.split("/")
            rows.append((Path(filename).stem, channel, actor, frame, before, after))
    if len(rows) != manifest.get("gaze_angle_clipped_count"):
        raise ValueError("Gaze correction count disagrees with smoothing manifest")
    return rows


def read_release(root: Path, estimation: Path, applied: Path) -> dict:
    qc = root / "qc"
    pre = qc / "pyfeat_v2_pre_correction"
    post = qc / "pyfeat_v2_post_correction"
    smooth = qc / "challis_smoothing"
    args = argparse.Namespace(
        input_qc_summary=qc / "ravdess_input_summary.json",
        raw_qc_summary=post / "qc_summary.json",
        smoothing_qc_summary=smooth / "smoothing_run_manifest.json",
        video_qc_summary=qc / "visualization_outputs_summary.json",
    )
    validate_qc_evidence(args)
    before = read_json(pre / "qc_summary.json")
    after = read_json(args.raw_qc_summary)
    manifest = read_json(args.smoothing_qc_summary)
    video = read_json(args.video_qc_summary)
    master = load_master_cutoffs(applied)
    estimate = load_master_cutoffs(estimation / "master_cutoffs.json")
    if hashlib.sha256(applied.read_bytes()).hexdigest() != manifest["master_digest"]:
        raise ValueError("The supplied master differs from the one used for smoothing")
    calibration = estimate["input"]
    if (
        calibration["corpus_type"] != "full"
        or calibration["selected_file_count"] != after["files_checked"]
        or calibration["manifest_digest"] != manifest["input_manifest_digest"]
        or estimate["estimation"] != master["estimation"]
        or estimate["filter"] != master["filter"]
    ):
        raise ValueError("Estimator settings or inputs are inconsistent with the release")
    trials, geometry = tracking_tables(qc)
    if (
        len(trials) != after["files_checked"]
        or trials.frames.sum() != after["total_extracted_rows"]
        or trials.actor.nunique() != 24
        or trials.channel.value_counts().to_dict() != {"song": 1012, "speech": 1440}
        or len(trials) != before["files_checked"]
        or trials.pre_missing.sum() != before["total_missing_cells"]
        or trials.repair_frame.count() != before["rows_with_missing_values"]
        or (trials.identities > 1).sum() != after["identity_fragmented_files"]
        or trials.metadata_delta.dropna().ne(0).sum() != after["metadata_decoded_count_disagreements"]
    ):
        raise ValueError("Trial-level evidence is inconsistent with the pre/post audit")
    reports = describe(qc, trials)
    validation, clipping = smoothing_tables(qc, trials, master)
    if clipping.clipped.sum() != manifest["clipped_value_count"]:
        raise ValueError("Clipping summary disagrees with smoothing manifest")
    cutoffs = cutoff_table(estimation, trials, master)
    pooled = cutoffs.loc[cutoffs.channel == "all"].set_index("pool_key")["median"]
    for field in ("geometric_cutoffs_hz", "independent_cutoffs_hz"):
        for key, value in estimate[field].items():
            if pooled.at[key] != value:
                raise ValueError(f"Estimated median for {key} differs from estimator record")
    counts = {f"{t.channel}/{t.actor}/{t.stem}.csv": t.frames for t in trials.itertuples()}
    corrections = gaze_corrections(smooth, counts, manifest)
    bounds = scan_raw(root / "01_raw_motion", counts, calibration["content_manifest_digest"])
    timing = read_json(root / "logs/release_timing.json")
    return {
        "pre": before,
        "post": after,
        "video": video,
        "trials": trials,
        "geometry": geometry,
        "stats": reports,
        "bounds": bounds,
        "validation": validation,
        "clipping": clipping,
        "gaze_corrections": corrections,
        "smoothing_date": manifest["created_at_utc"][:10],
        "smoothing_revision": (manifest.get("git_revision") or "unavailable")[:12],
        "smoothing_dirty": manifest.get("git_worktree_dirty"),
        "cutoffs": cutoffs,
        "geometry_columns": {k: len(v) for k, v in GEOMETRIC_COLUMN_GROUPS.items()},
        "date": timing["started_utc"][:10],
        "device": (timing["device"] or "unspecified device").upper(),
        "version": timing["packages"]["py-feat"],
        "revision": (timing["git_revision"] or "unavailable")[:12],
        "estimated_date": estimate["created_at_utc"][:10],
    }
