"""An example trial should be identical in the archives and extracted CSVs."""

from __future__ import annotations

import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from tools import worked_example as example


@pytest.fixture
def trial(tmp_path: Path) -> Path:
    path = tmp_path / f"{example.EXAMPLE}.csv"
    labels = ["Audiovisual", "Speech", "Happy", "Strong", "S2", "R1", "A4"]
    data = pd.DataFrame(
        {
            **dict(zip(example.FACTORS, labels, strict=True)),
            "input": f"Actor_04/{example.EXAMPLE}.mp4",
            "frame": [0, 1],
            "Time": [0, 0.033366667],
            "AU12": [0.4, 0.5],
            "Happy": [0.1, 0.8],
            **{name: [i, i + 2] for i, name in enumerate(example.X + example.Y)},
        }
    )
    data.to_csv(path, index=False)
    return path


def test_match_trial_and_motion(trial: Path, tmp_path: Path, monkeypatch) -> None:
    archive = tmp_path / "01_raw_motion.zip"
    with ZipFile(archive, "w") as z:
        z.write(trial, f"01_raw_motion/speech/Actor_04/{trial.name}")
    data = example.load_trial(archive)
    pd.testing.assert_frame_equal(data, example.load_trial(trial))
    with pytest.raises(ValueError, match="found 0"):
        example.load_trial(archive, "01-01-07-01-01-01-01")
    fig = example.animate(data)
    assert len(fig.frames) == 2
    face, marker = fig.frames[1].data
    assert len(face.x) == len(face.y) == 68
    assert (face.x[0], face.y[0]) == (2, 70)
    assert (marker.x[0], marker.y[0]) == (0.033366667, 0.5)
    output = tmp_path / "example.html"
    monkeypatch.setattr(sys, "argv", ["worked_example", str(archive), "--output", str(output)])
    example.main()
    assert "Plotly.addFrames" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "column,bad",
    [("Actor", "A6"), ("Emotion", "Calm"), ("input", "wrong.mp4"), ("frame", 3), ("Time", 1.5)],
)
def test_reject_misalignment(trial: Path, column: str, bad: str | float) -> None:
    data = pd.read_csv(trial)
    data.loc[1, column] = bad
    data.to_csv(trial, index=False)
    with pytest.raises(ValueError, match=column):
        example.load_trial(trial)
