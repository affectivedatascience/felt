"""Tests for the canonical seven-view batch renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools import generate_felt_visualization_set as renderer
from tools.generate_all_felt_visualizations import (
    DEFAULT_VIEW_NAMES,
    discover_csvs,
    missing_views,
)
from tools.generate_felt_visualization_set import (
    _draw_mesh_overlay,
    organized_output_paths,
)


@pytest.mark.parametrize("sign", [-1, 1])
def test_roll_projects_in_the_detector_coordinate_convention(sign: int) -> None:
    image = _draw_mesh_overlay(
        np.zeros((200, 200, 3), dtype=np.uint8),
        np.empty((0, 2)), np.empty((0, 2), dtype=int),
        color=(255, 255, 255, 255), width=1, label="",
        facebox=np.array([50, 50, 80, 80]), draw_facebox=False,
        pose=np.array([0, sign * np.pi / 4, 0]),
    )
    # Center (90, 90); positive roll sends red up-right and green down-right.
    np.testing.assert_array_equal(image[90 - sign * 15, 105], [255, 0, 0])
    np.testing.assert_array_equal(image[105, 90 + sign * 15], [0, 255, 0])


def test_discover_csvs_is_deterministic_and_filters_actor(tmp_path: Path) -> None:
    expected = []
    for channel in ("speech", "song"):
        for actor in (2, 1):
            path = tmp_path / channel / f"Actor_{actor:02d}" / f"{channel}-{actor}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("frame\n0\n", encoding="utf-8")
            if actor == 1:
                expected.append(path)

    discovered = discover_csvs(tmp_path, None, [1])

    assert discovered == expected


def test_missing_views_requires_all_seven_nonempty_products(tmp_path: Path) -> None:
    input_csv = tmp_path / "speech" / "Actor_01" / "01-01-01-01-01-01-01.csv"
    output_root = tmp_path / "video"
    paths = organized_output_paths(input_csv, output_root)

    assert missing_views(input_csv, output_root, overwrite=False) == DEFAULT_VIEW_NAMES

    first_view = DEFAULT_VIEW_NAMES[0]
    paths[first_view].parent.mkdir(parents=True)
    paths[first_view].write_bytes(b"video")
    assert first_view not in missing_views(input_csv, output_root, overwrite=False)

    paths[first_view].write_bytes(b"")
    assert first_view in missing_views(input_csv, output_root, overwrite=False)


def test_overwrite_selects_every_canonical_view(tmp_path: Path) -> None:
    input_csv = tmp_path / "song" / "Actor_01" / "01-02-01-01-01-01-01.csv"

    assert missing_views(input_csv, tmp_path / "video", overwrite=True) == DEFAULT_VIEW_NAMES


@pytest.mark.parametrize(("code", "channel"), [("01", "speech"), ("02", "song")])
def test_all_products_use_channel_and_canonical_landmark_names(
    tmp_path: Path, code: str, channel: str,
) -> None:
    stem = f"01-{code}-01-01-01-01-01"
    paths = organized_output_paths(tmp_path / "Actor_01" / f"{stem}.csv", tmp_path / "out")
    assert len(paths) == 7
    assert all(path.is_relative_to(tmp_path / "out" / channel) for path in paths.values())
    for view, product in [
        ("landmark_only_contours", "mesh_only_contours"),
        ("landmark_only_tessellation", "mesh_only_tessellation"),
    ]:
        assert paths[view] == (
            tmp_path / "out" / channel / "Landmark_only" / product /
            "Actor_01" / f"{product}_{stem}.mp4"
        )


@pytest.mark.parametrize("stem", ["trial", "01-03-01-01-01-01-01"])
def test_output_paths_reject_unknown_channel_or_incomplete_filename(tmp_path: Path, stem: str) -> None:
    with pytest.raises(ValueError, match="Invalid RAVDESS filename"):
        organized_output_paths(tmp_path / f"{stem}.csv", tmp_path / "out")


@pytest.mark.parametrize("input_column", [True, False])
def test_overlay_uses_numeric_actor_input(
    tmp_path: Path, monkeypatch, input_column: bool,
) -> None:
    stem = "01-01-01-01-01-01-01"
    video = tmp_path / "01" / f"{stem}.mp4"
    video.parent.mkdir()
    video.write_bytes(b"video")
    monkeypatch.setattr(renderer, "INPUT_DIR", tmp_path)
    data = pd.DataFrame({"input": [f"Actor_01/{stem}.mp4"]} if input_column else {})
    csv_path = tmp_path / "output" / "speech" / "Actor_01" / f"{stem}.csv"
    assert renderer.infer_source_video(data, csv_path) == video
