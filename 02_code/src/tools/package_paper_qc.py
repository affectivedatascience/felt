"""Collect the paper's QC evidence from one completed, timed FELT release."""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path


def package(root: Path) -> Path:
    qc = root / "qc"
    timing = json.loads((root / "logs/release_timing.json").read_text(encoding="utf-8"))
    if timing.get("completed") is not True:
        raise ValueError("A completed release timing record is required.")
    inputs = json.loads((qc / "ravdess_input_summary.json").read_text(encoding="utf-8"))
    selection = inputs.get("selected_stems", [])
    if timing.get("selected_stems", []) != selection:
        raise ValueError("QC trial selection differs from the completed run.")
    release = root / ("04_subset_archives" if selection else "04_release_archives")
    manifest = json.loads((release / "release_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("selected_stems", []) != selection:
        raise ValueError("QC trial selection differs from the archive manifest.")
    for stage in [*timing["stages"], *timing.get("prior_failed_attempts", [])]:
        stage["command"] = [
            str(Path(arg).relative_to(root).as_posix()) if Path(arg).is_relative_to(root) else arg
            for arg in stage["command"]
        ]

    # Explicit report names avoid collecting checkpoints, earlier experiments,
    # per-file absolute media paths, or previously packaged QC.
    reports = {
        "pyfeat_v2_pre_correction": ("qc_summary.json", "no_face_rows.csv"),
        "pyfeat_v2_post_correction": ("qc_summary.json", "identity_fragmentation_distribution.csv"),
        "raw_motion_report": (
            "raw_extraction_qc_counts.csv", "raw_extraction_failures.csv",
            "continuous_value_statistics.csv", "continuous_value_range_checks.csv",
            "out_of_frame_files.csv", "out_of_frame_coordinates.csv", "coordinate_file_summary.csv",
            "continuous_statistics_overview.png", "raw_extraction_qc_overview.png",
        ),
        "au_binary_histograms": ("au_histograms.png", "au_histogram_counts.csv", "au_binary_audit.csv"),
        "blendshape_histograms": (
            "blendshape_histograms_upper_face.png", "blendshape_histograms_lower_face.png",
            "blendshape_histogram_counts.csv", "blendshape_value_audit.csv",
        ),
        "challis_smoothing": ("smoothing_errors.csv", "smoothing_validation.csv", "clipping_summary.csv"),
    }
    paths = [qc / folder / name for folder, names in reports.items() for name in names]
    smoothing = qc / "challis_smoothing"
    smooth_manifest = json.loads((smoothing / "smoothing_run_manifest.json").read_text(encoding="utf-8"))
    if "gaze_angle_clipped_count" in smooth_manifest:
        paths.append(smoothing / "gaze_angle_corrections.csv")
    paths += [
        qc / "missing_value_correction_audit.csv", qc / "visualization_outputs_summary.json",
        release / "release_manifest.json", release / "SHA256SUMS.txt",
    ]
    for name in ("reference_comparison_raw.json", "reference_comparison_smooth.json"):
        if (qc / name).is_file():
            paths.append(qc / name)
    destination = release / ("subset_qc.zip" if selection else "paper_qc.zip")
    with tempfile.TemporaryDirectory(dir=release) as staging:
        temp = Path(staging) / destination.name
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in paths:
                bundle.write(path, path.relative_to(root).as_posix())
            for name, fields in (
                ("ravdess_input_summary.json", ("input_root",)),
                ("challis_smoothing/smoothing_run_manifest.json",
                 ("input_root", "output_root", "master_cutoffs_path")),
            ):
                summary = json.loads((qc / name).read_text(encoding="utf-8"))
                for field in fields:
                    summary.pop(field, None)
                bundle.writestr(f"qc/{name}", json.dumps(summary, indent=2))
            bundle.writestr("logs/release_timing.json", json.dumps(timing, indent=2))
        with zipfile.ZipFile(temp) as bundle:
            bad = bundle.testzip()
            if bad:
                raise ValueError(f"Unreadable QC archive member: {bad}")
        temp.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    print(package(parser.parse_args().output_root.resolve()))
