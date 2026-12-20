"""Run the documented FELT release from restored inputs and time each command."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from utils.felt_paths import INPUT_DIR
from utils.ffmpeg_runtime import resolve_ffmpeg_bin

SRC = Path(__file__).resolve().parent


def release_commands(root: Path, raw_qc_only: bool, device: str, render_workers: int = 8) -> list[list[str]]:
    qc = root / "qc"
    pre = qc / "pyfeat_v2_pre_correction"
    report = qc / "raw_motion_report"
    # A post-correction rerun must preserve the original pre-correction evidence.
    counts = (report if raw_qc_only else pre) / "frame_count.csv"
    commands = [["tools/validate_ravdess_inputs.py"]]
    if not raw_qc_only:
        commands += [
            ["1_extract_raw_tracking.py", "--dry-run", "--report",
             str(root / "logs" / "extraction_dry_run.csv")],
            ["1_extract_raw_tracking.py", "--device", device, "--workers", "1",
             "--batch-size", "1", "--pyfeat-num-workers", "0"],
        ]
    commands.append(["tools/qc_motion_csv_frame_counts.py", "--count-mode", "decoded",
                     "--workers", "8", "--report", str(counts)])
    audit = ["tools/qc_pyfeat_v2_extraction.py", "--frame-report", str(counts), "--qc-dir"]
    if not raw_qc_only:
        commands += [
            [*audit, str(pre)],
            ["tools/qc_missing_values.py", "--qc-dir", str(pre / "missing")],
            ["2_fill_missing_values.py", "--dry-run", "--audit",
             str(pre / "correction_preview.csv")],
            ["2_fill_missing_values.py"],
        ]
    commands += [
        [*audit, str(qc / "pyfeat_v2_post_correction")],
        ["tools/qc_raw_motion_continuous_statistics.py"],
        ["tools/qc_out_of_frame_coordinates.py"],
        ["tools/qc_summarize_raw_extraction.py", "--frame-report", str(counts),
         "--coordinate-report", str(report / "coordinate_file_summary.csv")],
        ["tools/plot_continuous_statistics_overview.py"],
        ["tools/plot_raw_extraction_qc_overview.py"],
        ["tools/qc_au_binary_histograms.py"],
        ["tools/qc_blendshape_histograms.py"],
    ]
    if not raw_qc_only:
        commands += [
            ["3_clean_signals.py", "--workers", "12"],
            ["4_generate_visualizations.py", "--dry-run", "--workers", str(render_workers)],
            ["4_generate_visualizations.py", "--workers", str(render_workers)],
            ["tools/qc_visualization_outputs.py", "--workers", "16"],
            ["5_package_release.py", "--dry-run"],
            ["5_package_release.py"],
        ]
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New directory for a timed release, or existing output for --raw-qc-only.")
    parser.add_argument("--input-root", type=Path, default=INPUT_DIR)
    parser.add_argument("--ffmpeg-bin", type=Path, help="Compatible FFmpeg and ffprobe directory.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--render-workers", type=int, default=8, help="Concurrent visualization trials.")
    parser.add_argument("--plan", action="store_true", help="Print commands and exit before writing.")
    parser.add_argument("--raw-qc-only", action="store_true", help="Audit existing corrected raw CSVs.")
    args = parser.parse_args()
    root = args.output_root.resolve()
    inputs = args.input_root.resolve()
    if args.render_workers < 1:
        parser.error("--render-workers must be positive")
    commands = release_commands(root, args.raw_qc_only, args.device, args.render_workers)
    print(f"Inputs: {inputs}\nOutputs: {root}", flush=True)
    for command in commands:
        print(shlex.join(["python", *command]), flush=True)
    if args.plan:
        return
    if not inputs.is_dir():
        parser.error(f"Input directory does not exist: {inputs}")
    if root == inputs or root.is_relative_to(inputs):
        parser.error("Choose an output directory outside the source videos.")
    if args.raw_qc_only and not (root / "01_raw_motion").is_dir():
        parser.error("--raw-qc-only requires an existing 01_raw_motion directory.")

    env = {**os.environ, "FELT_INPUT_DIR": str(inputs), "FELT_OUTPUT_DIR": str(root)}
    ffmpeg = resolve_ffmpeg_bin(args.ffmpeg_bin)
    if ffmpeg:
        env.update(FFMPEG_DIR=str(ffmpeg), PATH=str(ffmpeg) + os.pathsep + env["PATH"])
        env["IMAGEIO_FFMPEG_EXE"] = str(ffmpeg / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"))
    elif os.name == "nt":
        parser.error("Specify a shared FFmpeg 4–8 installation with --ffmpeg-bin.")
    if not args.raw_qc_only:
        root.mkdir(parents=True, exist_ok=False)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    record = logs / ("raw_qc_timing.json" if args.raw_qc_only else "release_timing.json")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=SRC, capture_output=True, text=True, check=False
    )
    timing = {
        "git_revision": revision.stdout.strip() or None,
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("py-feat", "torch", "torchvision", "torchcodec")},
        "started_utc": datetime.now(timezone.utc).isoformat(), "stages": [],
    }
    start = time.perf_counter()
    try:
        for binary in ("ffmpeg", "ffprobe"):
            info = subprocess.check_output([binary, "-version"], text=True, env=env)
            (logs / f"{binary}_version.txt").write_text(info, encoding="utf-8")
        for command in commands:
            print(f"Running {shlex.join(command)}", flush=True)
            stage_start = time.perf_counter()
            result = subprocess.run([sys.executable, *command], cwd=SRC, env=env, check=False)
            timing["stages"].append({"command": command, "elapsed_seconds": time.perf_counter() - stage_start,
                                     "exit_code": result.returncode})
            record.write_text(json.dumps(timing, indent=2), encoding="utf-8")
            result.check_returncode()
        timing["completed"] = True
    finally:
        timing["elapsed_seconds"] = time.perf_counter() - start
        timing["finished_utc"] = datetime.now(timezone.utc).isoformat()
        record.write_text(json.dumps(timing, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
