"""
Shared video-rendering helpers for FELT visualization scripts.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def open_video_writer(output_path: Path, fps: float, codec: str = "libx264"):
    """Use one encoder thread per stream on macOS during parallel rendering."""
    # Each process can write two overlays while simultaneously decoding a
    # source video. FFmpeg otherwise starts a full CPU pool for every stream.
    return imageio.get_writer(
        output_path,
        fps=fps,
        codec=codec,
        format="FFMPEG",
        macro_block_size=None,
        output_params=["-threads", "1", "-filter_threads", "1"] if sys.platform == "darwin" else [],
    )


def write_figures_to_video(
    figures: Iterable,
    output_path: Path,
    fps: int = 30,
    dpi: int = 100,
    codec: str = "libx264",
    set_size: tuple[int, int] | None = None,
) -> None:
    """Write a sequence of matplotlib figures to an H.264 mp4 video.

    Parameters
    ----------
    figures
        Iterable of matplotlib figure objects.
    output_path
        Output .mp4 path.
    fps
        Output video frame rate.
    dpi
        Figure rendering DPI.
    codec
        Video codec passed to imageio.
    set_size
        Optional `(width_px, height_px)` used to resize figures before rendering.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = open_video_writer(output_path, fps, codec)
    try:
        for fig in figures:
            try:
                if set_size is not None:
                    width_px, height_px = set_size
                    fig.set_size_inches(width_px / dpi, height_px / dpi)
                # Agg exposes the rendered RGBA pixels directly. Avoid a PNG
                # encode/decode round trip on every frame in all three plots.
                fig.set_dpi(dpi)
                fig.canvas.draw()
                writer.append_data(np.asarray(fig.canvas.buffer_rgba()))
            finally:
                plt.close(fig)
    finally:
        writer.close()
