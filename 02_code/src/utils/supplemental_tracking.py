"""Join per-trial FELT audits for Supplemental 3 without exposing local paths."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from utils.felt_paths import (
    actor_name,
    parse_ravdess_stem,
    should_process_full_av_speech_song,
    vocal_channel_folder,
)

_MANIFEST = Path(__file__).resolve().parents[2] / "config" / "missing_value_corrections_v2.csv"
_INTEGRITY = "extraction_integrity_file_summary.csv"
_FAMILIES = {"68-point landmarks": 136, "Face mesh x/y": 956}  # x and y only


def _records(path: Path, *, by_family: bool = False) -> dict:
    # Windows frame reports use backslashes. Normalize before checking uniqueness.
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    key = "relative_csv_path"
    table[key] = table[key].str.replace("\\", "/", regex=False)
    keys = [key, "family"] if by_family else [key]
    return table.set_index(keys, verify_integrity=True).to_dict("index")


def _repair(path: str, audit: dict, approved: dict, missing: int, frames: int) -> int | None:
    """Return the frame only when the reviewed detection required forward filling."""
    if path not in approved:
        if missing:
            raise ValueError(f"Unapproved missing cells in {path}")
        return None
    row, target = audit[path], approved[path]
    frame = int(row["frame"])
    status = row["status"]
    if (
        any(row[k] != target[k] for k in ("frame", "method", "expected_missing_cells"))
        or row["method"] != "forward_fill_failed_model_output"
        or not 0 < frame < frames
        or int(row["missing_cells_after"]) != 0
        or status not in {"filled", "already_corrected", "complete_detection"}
    ):
        raise ValueError(f"Invalid repair audit for {path}")
    # A rerun can report zero blanks after the original correction. The
    # pre-correction audit still establishes whether a repair was needed.
    expected = int(target["expected_missing_cells"])
    if (
        missing != (0 if status == "complete_detection" else expected)
        or int(row["missing_cells_before"]) != (expected if status == "filled" else 0)
        or int(row["overwritten_nonblank_cells"]) != int(status == "filled")
    ):
        raise ValueError(f"Inconsistent repair counts in {path}")
    return frame if missing else None


def _geometry(path: str, frames: int, coordinates: dict, outliers: dict, totals: dict) -> dict:
    """Retain the trial-level union of frames, even when both families flag them."""
    detail = outliers.get(path)
    flagged = int(detail["flagged_frames"]) if detail else 0
    first = last = None
    excess = 0.0
    if detail:
        ids = {int(i) for i in detail["flagged_frame_ids"].split(";")}
        first, last = int(detail["first_flagged_frame"]), int(detail["last_flagged_frame"])
        excess = float(detail["max_excess_pixels"])
        if (
            int(detail["total_frames"]) != frames
            or len(ids) != flagged
            or (first, last) != (min(ids), max(ids))
            or not 0 <= first <= last < frames
            or not math.isfinite(excess)
            or excess <= 0
        ):
            raise ValueError(f"Invalid out-of-frame details for {path}")

    counts = []
    family_frames = 0
    for family, width in _FAMILIES.items():
        row = coordinates[path, family]
        cells, n = int(row["flagged_cells"]), int(row["flagged_frames"])
        if (
            int(row["frames"]) != frames
            or int(row["cells"]) != frames * width
            or int(row["invalid_cells"]) != 0
            or not 0 <= n <= flagged
            or not n <= cells <= n * width
        ):
            raise ValueError(f"Inconsistent {family} counts for {path}")
        counts.append(cells)
        family_frames += n
        totals[family]["cells"] += frames * width
        totals[family]["flagged_cells"] += cells
        totals[family]["flagged_frames"] += n
        totals[family]["flagged_trials"] += int(n > 0)

    if flagged > family_frames or counts != [
        int(detail[k]) if detail else 0 for k in ("landmark_68_cells", "mesh_xy_cells")
    ]:
        raise ValueError(f"Out-of-frame and coordinate summaries disagree for {path}")
    return {
        "flagged_frames": flagged,
        "landmark_cells": counts[0],
        "mesh_cells": counts[1],
        "max_excess_px": excess,
        "first_flagged": first,
        "last_flagged": last,
    }


def tracking_tables(qc: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all trials with overlapping diagnostics, and two per-family totals."""
    before = qc / "pyfeat_v2_pre_correction"
    reports = qc / "raw_motion_report"
    pre = _records(before / _INTEGRITY)
    post = _records(qc / "pyfeat_v2_post_correction" / _INTEGRITY)
    frame_counts = _records(before / "frame_count.csv")
    approved = _records(_MANIFEST)
    audit = _records(qc / "missing_value_correction_audit.csv")
    coordinates = _records(reports / "coordinate_file_summary.csv", by_family=True)
    outliers = _records(reports / "out_of_frame_files.csv")

    if not post or pre.keys() != post.keys() or frame_counts.keys() != post.keys():
        raise ValueError("Pre/post tracking and decoded frame reports cover different trials")
    if audit.keys() != approved.keys() & post.keys():
        raise ValueError("Correction audit does not match the reviewed trial selection")
    if not outliers.keys() <= post.keys() or coordinates.keys() != {
        (path, family) for path in post for family in _FAMILIES
    }:
        raise ValueError("Coordinate reports do not match tracking trials and families")

    totals = {
        family: {
            "family": family,
            "cells": 0,
            "flagged_cells": 0,
            "flagged_frames": 0,
            "flagged_trials": 0,
        }
        for family in _FAMILIES
    }
    rows = []
    for path in sorted(post):
        stem = Path(path).stem
        code = parse_ravdess_stem(stem)
        actor, channel = actor_name(code.actor), vocal_channel_folder(code)
        if (
            not re.fullmatch(r"(?:[0-9]{2}-){6}[0-9]{2}", stem)
            or not should_process_full_av_speech_song(code)
            or not 1 <= code.actor <= 24
            or path != f"{channel}/{actor}/{stem}.csv"
        ):
            raise ValueError(f"Invalid trial path: {path}")
        counts, trial = frame_counts[path], post[path]
        frames = int(counts["video_decoded_frames"])
        rows_on_disk = (counts["csv_data_rows"], pre[path]["rows"], trial["rows"])
        if frames <= 0 or any(int(n) != frames for n in rows_on_disk):
            raise ValueError(f"Decoded and tracked frame counts disagree for {path}")
        metadata = counts["video_metadata_frames"]
        delta = int(metadata) - frames if metadata else None
        if counts["delta_metadata_minus_decoded"] != (str(delta) if delta is not None else ""):
            raise ValueError(f"Inconsistent container frame delta for {path}")
        identities, score = int(trial["identity_count"]), float(trial["face_score_min"])
        if (
            int(trial["missing_cells"])
            or int(trial["infinite_cells"])
            or identities < 1
            or not 0 <= score <= 1
        ):
            raise ValueError(f"Invalid post-correction tracking values for {path}")
        missing = int(pre[path]["missing_cells"])
        repair = _repair(path, audit, approved, missing, frames)
        flags = _geometry(path, frames, coordinates, outliers, totals)
        rows.append(
            dict(
                stem=stem,
                actor=actor,
                channel=channel,
                frames=frames,
                metadata_delta=delta,
                identities=identities,
                pre_missing=missing,
                repair_frame=repair,
                source_frame=repair - 1 if repair is not None else None,
                **flags,
                min_face_score=score,
                flagged=bool(delta or identities > 1 or missing or flags["flagged_frames"]),
            )
        )

    trials = pd.DataFrame(rows)
    # Preserve genuine zero-based frame IDs and leave inapplicable cells blank.
    for col in ("metadata_delta", "repair_frame", "source_frame", "first_flagged", "last_flagged"):
        trials[col] = pd.Series([row[col] for row in rows], dtype=object)
    return trials, pd.DataFrame(totals.values())
