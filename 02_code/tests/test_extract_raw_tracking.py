from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "1_extract_raw_tracking.py"
SPEC = importlib.util.spec_from_file_location("extract_raw_tracking_under_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
extractor = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = extractor
SPEC.loader.exec_module(extractor)


def test_build_tasks_supports_separate_input_and_output_roots(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "raw"
    actor_dir = input_root / "Actor_01"
    actor_dir.mkdir(parents=True)
    target = actor_dir / "01-01-01-01-01-01-01.mp4"
    target.touch()
    (actor_dir / "02-01-01-01-01-01-01.mp4").touch()

    filters = extractor.TaskFilters(
        start_actor=1,
        end_actor=1,
        actors=(),
        vocal_channel="all",
        stems=(),
        file_list=None,
        limit=None,
        first=False,
    )

    tasks = extractor.build_tasks(filters, input_root, output_root)

    assert tasks == [
        extractor.DetectionTask(
            video_path=target,
            csv_path=output_root
            / "speech"
            / "Actor_01"
            / "01-01-01-01-01-01-01.csv",
        )
    ]


def test_cpu_device_configures_single_thread_native_libraries(
    monkeypatch,
) -> None:
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.delenv(name, raising=False)

    extractor.configure_compute_environment("cpu")

    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["VECLIB_MAXIMUM_THREADS"] == "1"
    assert os.environ["NUMEXPR_NUM_THREADS"] == "1"


def test_save_prediction_csv_canonicalizes_source_path(tmp_path: Path) -> None:
    prediction = pd.DataFrame(
        {
            "input": [r"E:\old\machine\Actor_03\trial.mp4"],
            "frame": [0],
        }
    )
    output = tmp_path / "raw" / "trial.csv"

    extractor.save_prediction_csv(
        prediction,
        output,
        tmp_path / "input" / "Actor_03" / "trial.mp4",
    )

    saved = pd.read_csv(output)
    assert saved["input"].tolist() == ["Actor_03/trial.mp4"]


def test_numeric_actors_produce_canonical_references_and_only_full_av(tmp_path: Path) -> None:
    inputs = tmp_path / "video"
    folder = inputs / "18"
    folder.mkdir(parents=True)
    speech = folder / "01-01-08-02-02-02-18.mp4"
    for trial in (speech, folder / "01-02-01-01-01-01-18.mp4",
                  folder / "02-01-08-02-02-02-18.mp4", folder / "01-01-01-01-01-01-15.mp4"):
        trial.touch()
    raw = tmp_path / "raw"
    tasks = extractor.build_tasks(input_dir=inputs, raw_motion_dir=raw)
    assert tasks == [extractor.DetectionTask(speech, raw / "speech/Actor_18" / (speech.stem + ".csv"))]
    assert extractor.canonical_source_reference(speech) == f"Actor_18/{speech.name}"
    assert not raw.exists()
    assert len(list(folder.iterdir())) == 4


def test_extractor_rejects_writes_under_inputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--input-root", str(tmp_path),
                                     "--raw-output-root", str(tmp_path / "raw"), "--dry-run"])
    assert extractor.main() == 2
    assert not list(tmp_path.iterdir())


def test_interrupted_write_is_not_reused(tmp_path: Path, monkeypatch) -> None:
    saved = tmp_path / "trial.csv"
    saved.write_text("previous", encoding="utf-8")

    def interrupted(self, path):
        path.write_text("partial", encoding="utf-8")
        raise OSError("no space")

    monkeypatch.setattr(pd.DataFrame, "to_csv", interrupted)
    with pytest.raises(OSError, match="no space"):
        extractor.save_prediction_csv(pd.DataFrame({"input": ["a"]}), saved, Path("03/trial.mp4"))
    assert saved.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [saved]


def test_mps_requires_available_hardware_and_respects_explicit_fallback(monkeypatch) -> None:
    from types import SimpleNamespace

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTORCH_ENABLE_MPS_FALLBACK"):
        monkeypatch.delenv(name, raising=False)
    extractor.configure_compute_environment("mps")
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    extractor.configure_compute_environment("mps")
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(RuntimeError, match="--device cpu"):
        extractor.check_mps_available(torch)
    torch.backends.mps.is_available = lambda: True
    extractor.check_mps_available(torch)


def test_cuda_leaves_native_threads_alone(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    extractor.configure_compute_environment("cuda")
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ


def test_mps_detection_uses_cpu_crop_and_restores_metal_even_after_error(monkeypatch):
    from types import SimpleNamespace

    class Detector:
        device = "mps"
        face_detector = SimpleNamespace(device="mps")

        def detect_faces(self, images, face_detection_threshold):
            assert self.device == "cpu"
            assert self.face_detector.device == "mps"
            assert face_detection_threshold == 0.83
            if images is None:
                raise ValueError("bad frame")
            return images

    # Exercise the adapter without requiring a Metal device, model downloads
    # or any shared FFmpeg libraries on the test host.
    monkeypatch.setitem(sys.modules, "feat", SimpleNamespace(Detectorv2=Detector))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=str))
    spec = importlib.util.spec_from_file_location(
        "mps_detector_under_test", SCRIPT.parent / "utils/mps_detector.py"
    )
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    detector = adapter.MPSDetector()
    assert detector.detect_faces("frame", 0.83) == "frame"
    assert detector.device == "mps"
    with pytest.raises(ValueError, match="bad frame"):
        detector.detect_faces(None, 0.83)
    assert detector.device == "mps"
