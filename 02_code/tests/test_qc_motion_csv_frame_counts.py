import sys
from pathlib import Path

import pytest
from tools import qc_motion_csv_frame_counts as qc


@pytest.mark.parametrize(
    ("decoded", "metadata", "mode", "expected_code", "expected_status"),
    [
        (2, 3, "decoded", 0, "video_frame_count_disagreement"),
        (1, 2, "decoded", 1, "frame_count_mismatch"),
        (2, 3, "metadata", 1, "frame_count_mismatch"),
        (1, 2, "metadata", 1, "video_frame_count_disagreement"),
    ],
)
def test_gate_uses_decoded_rows_and_preserves_diagnostics(
    tmp_path: Path, monkeypatch, decoded, metadata, mode, expected_code, expected_status
) -> None:
    source = tmp_path / "source"
    raw = tmp_path / "raw"
    source.mkdir()
    raw.mkdir()
    (source / "trial.mp4").touch()
    (raw / "trial.csv").write_text("frame\n0\n1\n", encoding="utf-8")
    report = tmp_path / "frame_count.csv"
    monkeypatch.setattr(sys, "argv", ["qc", "--csv-root", str(raw), "--video-root", str(source),
                                      "--count-mode", mode, "--report", str(report)])
    monkeypatch.setattr(qc, "ffprobe_video_stats", lambda path: qc.VideoStats(metadata, decoded, "", "", ""))
    assert qc.main() == expected_code
    assert expected_status in report.read_text(encoding="utf-8").splitlines()[1]
