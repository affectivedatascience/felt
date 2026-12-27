"""Check joins, distinctions between flags and zero, and the reviewed repair."""

from pathlib import Path

import pandas as pd
import pytest
from utils.supplemental_tracking import tracking_tables

SONG = "song/Actor_10/01-02-05-01-01-01-10.csv"
SPEECH = "speech/Actor_01/01-01-01-01-01-01-01.csv"
PRE = "pyfeat_v2_pre_correction/"
POST = "pyfeat_v2_post_correction/"
INTEGRITY = "extraction_integrity_file_summary.csv"
AUDIT = "missing_value_correction_audit.csv"
RAW = "raw_motion_report/"


@pytest.fixture
def qc(tmp_path: Path) -> Path:
    def write(name: str, rows: list[dict]) -> None:
        dest = tmp_path / name
        dest.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(dest, index=False)

    trials = [SONG, SPEECH]
    for stage in (PRE, POST):
        write(
            stage + INTEGRITY,
            [
                {
                    "relative_csv_path": p,
                    "rows": 40,
                    "identity_count": 2 if p == SONG else 1,
                    "missing_cells": 2177 if stage == PRE and p == SONG else 0,
                    "infinite_cells": 0,
                    "face_score_min": 0.999,
                }
                for p in trials
            ],
        )
    write(
        PRE + "frame_count.csv",
        [
            {
                "relative_csv_path": p.replace("/", "\\"),
                "video_decoded_frames": 40,
                "csv_data_rows": 40,
                "video_metadata_frames": 39 if p == SONG else 40,
                "delta_metadata_minus_decoded": -1 if p == SONG else 0,
            }
            for p in reversed(trials)
        ],
    )
    write(
        AUDIT,
        [
            {
                "relative_csv_path": SONG,
                "frame": 36,
                "method": "forward_fill_failed_model_output",
                "expected_missing_cells": 2177,
                "missing_cells_before": 2177,
                "missing_cells_after": 0,
                "overwritten_nonblank_cells": 1,
                "status": "filled",
            }
        ],
    )
    write(
        RAW + "coordinate_file_summary.csv",
        [
            {
                "relative_csv_path": p,
                "family": family,
                "frames": 40,
                "cells": 40 * width,
                "invalid_cells": 0,
                "flagged_cells": int(p == SONG),
                "flagged_frames": int(p == SONG),
            }
            for p in trials
            for family, width in [("68-point landmarks", 136), ("Face mesh x/y", 956)]
        ],
    )
    write(
        RAW + "out_of_frame_files.csv",
        [
            {
                "relative_csv_path": SONG,
                "total_frames": 40,
                "flagged_frames": 1,
                "flagged_frame_ids": "0",
                "landmark_68_cells": 1,
                "mesh_xy_cells": 1,
                "first_flagged_frame": 0,
                "last_flagged_frame": 0,
                "max_excess_pixels": 1.25,
            }
        ],
    )
    return tmp_path


def test_distinct_frames_and_absent_flags(qc: Path) -> None:
    data, geometry = tracking_tables(qc)
    song, speech = data.itertuples(index=False)
    assert song.flagged and song.metadata_delta == -1 and song.identities == 2
    assert (song.repair_frame, song.source_frame, song.pre_missing) == (36, 35, 2177)
    assert song.first_flagged == song.last_flagged == 0 and song.flagged_frames == 1
    assert not speech.flagged and speech.flagged_frames == speech.metadata_delta == 0
    assert speech.first_flagged is speech.repair_frame is speech.source_frame is None
    assert geometry["flagged_frames"].tolist() == [1, 1]
    assert geometry["cells"].tolist() == [80 * 136, 80 * 956]


def test_valid_complete_detection_and_unreported_metadata(qc: Path) -> None:
    pre_path = qc / (PRE + INTEGRITY)
    pre = pd.read_csv(pre_path)
    pre["missing_cells"] = 0
    pre.to_csv(pre_path, index=False)
    audit = pd.read_csv(qc / AUDIT)
    audit["status"] = "complete_detection"
    audit[["missing_cells_before", "overwritten_nonblank_cells"]] = 0
    audit.to_csv(qc / AUDIT, index=False)
    path = qc / PRE / "frame_count.csv"
    metadata = pd.read_csv(path, dtype=str)
    metadata.loc[0, ["video_metadata_frames", "delta_metadata_minus_decoded"]] = ""
    metadata.to_csv(path, index=False)
    trials, _ = tracking_tables(qc)
    assert trials["repair_frame"].tolist() == [None, None]
    assert trials["metadata_delta"].tolist() == [-1, None]


@pytest.mark.parametrize(
    "file,field,value",
    [
        (AUDIT, "frame", 37),
        (AUDIT, "missing_cells_before", 100),
        (AUDIT, "status", "would_fill"),
        (POST + INTEGRITY, "missing_cells", 1),
        (PRE + INTEGRITY, "relative_csv_path", SPEECH),
        (PRE + "frame_count.csv", "relative_csv_path", "different.csv"),
        (PRE + "frame_count.csv", "video_decoded_frames", 39),
        (RAW + "out_of_frame_files.csv", "flagged_frames", 2),
        (RAW + "coordinate_file_summary.csv", "flagged_cells", 2),
    ],
)
def test_inconsistent_evidence_fails(qc: Path, file: str, field: str, value: object) -> None:
    path = qc / file
    changed = pd.read_csv(path)
    changed.loc[0, field] = value
    changed.to_csv(path, index=False)
    with pytest.raises(ValueError):
        tracking_tables(qc)
