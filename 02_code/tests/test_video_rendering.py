"""Check plotted frames against the original savefig/PNG rendering path."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from utils import video_rendering


@pytest.mark.parametrize("dpi", [100, 120])
def test_direct_agg_pixels_match_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dpi: int,
) -> None:
    writer = Mock()
    monkeypatch.setattr(video_rendering.imageio, "get_writer", Mock(return_value=writer))
    fig, ax = video_rendering.plt.subplots(figsize=(720 / dpi, 720 / dpi))
    ax.plot([2, 5, 4], label="Mesh")
    ax.set_title("Source frame 17")
    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=dpi)
        buffer.seek(0)
        expected = video_rendering.imageio.imread(buffer)

    video_rendering.write_figures_to_video(
        [fig], tmp_path / "view.mp4", dpi=dpi, set_size=(720, 720)
    )

    np.testing.assert_array_equal(writer.append_data.call_args.args[0], expected)
    writer.close.assert_called_once()
    assert not video_rendering.plt.fignum_exists(fig.number)
