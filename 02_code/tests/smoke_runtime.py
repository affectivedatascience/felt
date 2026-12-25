"""Exercise the installed FELT runtime with synthetic frames and no model weights."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    from utils.ffmpeg_runtime import (
        configure_ffmpeg_dlls,
        prepare_ffmpeg_cli,
        resolve_ffprobe,
    )
    from utils.tracking_runtime import DEFAULT_DEVICE, configure_compute_environment

    configure_compute_environment("cpu")
    ffmpeg = prepare_ffmpeg_cli()
    if ffmpeg is None or (ffprobe := resolve_ffprobe(ffmpeg)) is None:
        raise RuntimeError("Shared FFmpeg and ffprobe are required")
    configure_ffmpeg_dlls(ffmpeg)

    # Match the extractor's OpenMP import order. Constructing a detector
    # would download model weights, so only check that the class loads.
    import feat
    import numpy as np
    import torch
    from torchcodec.decoders import VideoDecoder

    from tools.qc_visualization_outputs import DEFAULT_VIEW_NAMES, check_video
    from utils.video_rendering import open_video_writer

    print(f"{platform.machine()} / {feat.Detectorv2.__name__} / torch {torch.__version__} / {ffmpeg}")
    if sys.platform == "win32":
        assert DEFAULT_DEVICE == "cuda" and torch.version.cuda == "13.0"
    elif sys.platform == "darwin":
        assert platform.machine() == "arm64" and DEFAULT_DEVICE == "cpu"
        assert torch.backends.mps.is_built()

    with TemporaryDirectory() as folder:
        root = Path(folder)
        clip = root / "synthetic video.mp4"
        levels = [0, 100, 200]
        with open_video_writer(clip, fps=30) as writer:
            for level in levels:
                writer.append_data(np.full((720, 720, 3), level, dtype=np.uint8))

        report = check_video(
            root / "synthetic.csv", root, DEFAULT_VIEW_NAMES[0], clip, len(levels), ffprobe
        )
        assert report.status == "ok", report
        frames = VideoDecoder(str(clip))[:]
        assert frames.shape == (len(levels), 3, 720, 720)
        means = frames.float().mean(dim=(1, 2, 3))
        torch.testing.assert_close(means, torch.tensor(levels).float(), atol=3, rtol=0)
        print(f"FELT QC and TorchCodec passed for {report.decoded_frames} H.264 frames")

    device = "mps" if sys.platform == "darwin" else "cuda"
    available = torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()
    if available:
        sample = frames[:, :, :16, :16].float()
        torch.testing.assert_close((sample.to(device) * 2).cpu(), sample * 2)
        print(f"{device.upper()} tensor calculation passed")
    else:
        print(f"{device.upper()} unavailable on this runner. GPU calculation skipped.")


if __name__ == "__main__":
    main()
