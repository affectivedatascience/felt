"""Exercise export-only metadata, alignment and recycling of verified archives."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pandas as pd
import pytest

from tools import create_release_archives as archives
from tools import repackage_release as repack
from tools.plot_felt_sequence import time_values
from tools.release_metadata import COLUMNS, enrich_motion_csv, factor_labels

STEM = "01-01-06-01-02-01-12"
RELATIVE = f"speech/Actor_12/{STEM}.csv"
REFERENCE = f"Actor_12/{STEM}.mp4"
RAW = f',AU12,input,frame\r\n0,0.10300,"{REFERENCE}",0\r\n1,1.2e-07,{REFERENCE},1'.encode()
SMOOTH = f"frame,AU12,input\n0,0.10300,{REFERENCE}\n1,1.2e-07,{REFERENCE}\n".encode()


@pytest.fixture(autouse=True)
def miniature_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "tools.release_metadata.WORKING_WIDTHS", {"01_raw_motion": 4, "02_smoothed_motion": 3}
    )


def test_decode_levels_in_filename_order() -> None:
    assert factor_labels(STEM) == (
        "Audiovisual",
        "Speech",
        "Fearful",
        "Normal",
        "S2",
        "R1",
        "A12",
    )
    assert factor_labels("02-02-03-02-01-02-04") == (
        "Video-only",
        "Song",
        "Happy",
        "Strong",
        "S1",
        "R2",
        "A4",
    )
    assert factor_labels("03-01-08-02-01-02-24")[0] == "Audio-only"
    assert [factor_labels(f"01-01-{i:02}-01-02-01-12")[2] for i in range(1, 9)] == [
        "Neutral",
        "Calm",
        "Happy",
        "Sad",
        "Angry",
        "Fearful",
        "Disgust",
        "Surprise",
    ]


@pytest.mark.parametrize(
    "stem",
    [
        "0-1-3-1-1-1-1",
        "01-00-01-01-01-01-01",
        "01-01-09-01-01-01-01",
        "01-01-01-01-01-01-00",
        "01-01-01-01-01-01-25",
    ],
)
def test_invalid_filename(stem: str) -> None:
    with pytest.raises(ValueError):
        factor_labels(stem)


@pytest.mark.parametrize("component,source", [(repack.MOTION[0], RAW), (repack.MOTION[1], SMOOTH)])
def test_reversible_enrichment(component: str, source: bytes) -> None:
    member = f"{component}/{RELATIVE}"
    result, count = enrich_motion_csv(member, source)
    assert count == 2
    lines = [line.split(b",", 9) for line in result.splitlines(keepends=True)]
    assert lines[0][1:9] == [name.encode() for name in COLUMNS]
    assert b",".join(lines[1][1:9]) == b"Audiovisual,Speech,Fearful,Normal,S2,R1,A12,0.000000000"
    assert lines[2][8] == b"0.033366667"
    assert b"".join(row[0] + b"," + row[9] for row in lines) == source
    with pytest.raises(ValueError, match="already present"):
        enrich_motion_csv(member, result)


@pytest.mark.parametrize(
    "payload",
    [
        RAW.replace(b"Actor_12", b"Actor_11"),
        RAW.replace(b",AU12", b""),
        RAW.replace(b",frame", b",other"),
        RAW.replace(b"\r\n1,", b"\r\n2,"),
        RAW[:-1] + b"3",
        RAW + b",",
        SMOOTH,
        b",input,frame\n",
    ],
)
def test_reject_invalid_rows(payload: bytes) -> None:
    with pytest.raises(ValueError):
        enrich_motion_csv(f"01_raw_motion/{RELATIVE}", payload)


@pytest.mark.parametrize(
    "member",
    [
        "01_raw_motion/speech/Actor_12/01-01-01-02-02-01-12.csv",
        "02_smoothed_motion/song/Actor_01/01-02-08-01-02-01-01.csv",
        "02_smoothed_motion/song/Actor_18/01-02-03-01-01-02-18.csv",
        "01_raw_motion/song/Actor_12/01-01-06-01-02-01-12.csv",
    ],
)
def test_unavailable_trials_and_inconsistent_paths(member: str) -> None:
    with pytest.raises(ValueError, match="design|path"):
        enrich_motion_csv(member, RAW)


def test_frame_alignment_and_plot_time() -> None:
    with pytest.raises(ValueError, match="frame counts"):
        archives.check_motion_frames({STEM: 2}, {STEM: 1}, full=False)
    with pytest.raises(ValueError, match="2,452"):
        archives.check_motion_frames({STEM: 2}, {STEM: 2}, full=True)
    trial = pd.DataFrame({"Time": [0, 1.001], "approx_time": ["00:00", "00:01"], "frame": [0, 30]})
    assert time_values(trial, 30).tolist() == [0, 1.001]
    assert time_values(trial.drop(columns="Time"), 30).tolist() == [0, 1]


def test_repackage_in_fresh_directory_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check a miniature complete release using the same manifest checks as production."""
    monkeypatch.setattr(repack, "TRIAL_COUNT", 1)
    monkeypatch.setattr(archives, "TRIAL_COUNT", 1)
    monkeypatch.setattr(archives, "FRAME_COUNT", 2)
    original, review = tmp_path / "original", tmp_path / "review"
    original.mkdir()
    records = []
    for component, data in zip((*repack.MOTION, repack.VIDEO), (RAW, SMOOTH, None), strict=True):
        path = original / f"{component}.zip"
        root = component if data else component + "/felt_visualization_set"
        with ZipFile(path, "w", compression=ZIP_DEFLATED if data else ZIP_STORED) as z:
            if data:
                z.writestr(f"{root}/{RELATIVE}", data)
            else:
                for i in range(7):
                    z.writestr(f"{root}/{i}.mp4", b"test")
            names = z.namelist()
        records.append(archives.archive_record(path, root, archives.verify_archive(path, names)))
    archives.write_release_metadata(original, records)
    baseline = {p: p.read_bytes() for p in original.iterdir()}
    for invalid in (original, original / "child"):
        with pytest.raises(ValueError, match="new output directory"):
            repack.repackage(original, invalid)
    repack.repackage(original, review)
    manifest = json.loads((review / "release_manifest.json").read_bytes())
    assert manifest["archives"][2] == records[2]
    assert (review / "03_smoothed_video.zip").read_bytes() == (
        original / "03_smoothed_video.zip"
    ).read_bytes()
    for record in manifest["archives"][:2]:
        with ZipFile(review / record["archive_name"]) as z:
            assert b"Modality,Channel,Emotion" in z.read(z.namelist()[0])
    repack.verify_source(review)
    with pytest.raises(ValueError, match="already present"):
        repack.repackage(review, tmp_path / "double")
    assert not (tmp_path / "double").exists()
    with pytest.raises(ValueError, match="new output directory"):
        repack.repackage(original, review)
    assert baseline == {p: p.read_bytes() for p in original.iterdir()}
    (original / "SHA256SUMS.txt").write_text("invalid\n" * 3)
    with pytest.raises(ValueError, match="checksum mismatch"):
        repack.repackage(original, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
