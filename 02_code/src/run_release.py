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
from utils.ffmpeg_runtime import configure_ffmpeg_environment, resolve_ffmpeg_bin
from utils.tracking_runtime import DEFAULT_DEVICE, DEVICES

SRC = Path(__file__).resolve().parent


def release_commands(
    root: Path, raw_qc_only: bool, device: str, render_workers: int = 8,
    *, tracking_workers: int = 1, batch_size: int = 1, pyfeat_num_workers: int = 0,
    frame_workers: int = 8, smoothing_workers: int = 12, video_qc_workers: int = 16,
    stems: tuple[str, ...] = (),
) -> list[list[str]]:
    selection = [arg for stem in stems for arg in ("--stem", stem)]
    track = ["1_extract_raw_tracking.py", "--device", device, "--workers", str(tracking_workers),
             "--batch-size", str(batch_size), "--pyfeat-num-workers", str(pyfeat_num_workers),
             *selection]
    repair = ["2_fill_missing_values.py", *selection]
    if device in ("cpu", "mps"):
        repair.append("--allow-complete")
    qc = root / "qc"
    pre = qc / "pyfeat_v2_pre_correction"
    report = qc / "raw_motion_report"
    # A post-correction rerun must preserve the original pre-correction evidence.
    counts = (report if raw_qc_only else pre) / "frame_count.csv"
    commands = [["tools/validate_ravdess_inputs.py", *selection]]
    if not raw_qc_only:
        commands += [
            [*track, "--dry-run", "--report",
             str(root / "logs" / "extraction_dry_run.csv")],
            track,
        ]
    commands.append(["tools/qc_motion_csv_frame_counts.py", "--count-mode", "decoded",
                     "--workers", str(frame_workers), "--report", str(counts)])
    audit = ["tools/qc_pyfeat_v2_extraction.py", "--frame-report", str(counts), "--qc-dir"]
    if not raw_qc_only:
        commands += [
            [*audit, str(pre)],
            ["tools/qc_missing_values.py", "--qc-dir", str(pre / "missing")],
            [*repair, "--dry-run", "--audit",
             str(pre / "correction_preview.csv")],
            repair,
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
            ["3_clean_signals.py", "--workers", str(smoothing_workers),
             *(["--allow-input-manifest-mismatch"] if stems else [])],
            ["4_generate_visualizations.py", "--dry-run", "--workers", str(render_workers)],
            ["4_generate_visualizations.py", "--workers", str(render_workers)],
            ["tools/qc_visualization_outputs.py", "--workers", str(video_qc_workers)],
        ]
        if not stems:
            # Compare this run's estimates with the cutoffs already applied.
            # Manuscript files stay separate from the dataset archives.
            commands += [
                ["tools/estimate_challis_cutoffs.py", "--input-root", str(root / "01_raw_motion"),
                 "--qc-root", str(qc / "cutoff_estimation"),
                 "--log-file", str(root / "logs" / "supplemental_cutoffs.log"),
                 "--include-action-units", "--include-blendshapes", "--corpus-type", "full",
                 "--workers", str(smoothing_workers)],
                ["tools/generate_supplemental_qc.py", "--output-root", str(root)],
            ]
        commands += [
            ["5_package_release.py", "--dry-run", *selection],
            ["5_package_release.py", *selection],
        ]
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New directory for a timed release, or existing output for --raw-qc-only.")
    parser.add_argument("--input-root", type=Path, default=INPUT_DIR)
    parser.add_argument("--ffmpeg-bin", type=Path, help="Compatible FFmpeg and ffprobe directory.")
    parser.add_argument("--device", choices=DEVICES, default=DEFAULT_DEVICE,
                        help="Tracking device (default: %(default)s).")
    parser.add_argument("--tracking-workers", "--workers", type=int, default=1,
                        help="Concurrent tracking processes, each with a separate detector.")
    parser.add_argument("--batch-size", type=int, default=1, help="Tracking frames per batch.")
    parser.add_argument("--pyfeat-num-workers", type=int, default=0,
                        help="Data loader workers per detector.")
    parser.add_argument("--stem", action="append", default=[],
                        help="Build a labelled test subset from a full input tree. Repeat for each trial.")
    parser.add_argument("--frame-workers", type=int, default=8)
    parser.add_argument("--smoothing-workers", type=int, default=12)
    parser.add_argument("--video-qc-workers", type=int, default=16)
    parser.add_argument("--render-workers", type=int, default=8, help="Concurrent visualization trials.")
    parser.add_argument("--plan", action="store_true", help="Print commands and exit before writing.")
    parser.add_argument("--raw-qc-only", action="store_true", help="Audit existing corrected raw CSVs.")
    args = parser.parse_args()
    root = args.output_root.resolve()
    inputs = args.input_root.resolve()
    for option in ("tracking_workers", "batch_size", "frame_workers", "smoothing_workers",
                   "render_workers", "video_qc_workers"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if args.pyfeat_num_workers < 0:
        parser.error("--pyfeat-num-workers must be nonnegative")
    summary = root / "qc" / "ravdess_input_summary.json"
    if args.raw_qc_only and summary.is_file():
        # A re-audit must not replace the original full/subset inventory with
        # a different selection before discovering that the CSVs disagree.
        original = json.loads(summary.read_text(encoding="utf-8")).get("selected_stems", [])
        if args.stem and sorted(args.stem) != original:
            parser.error("The requested stems differ from the original run.")
        args.stem = original
    if len(set(args.stem)) != len(args.stem):
        parser.error("Duplicate --stem selection")
    commands = release_commands(
        root, args.raw_qc_only, args.device, args.render_workers,
        tracking_workers=args.tracking_workers, batch_size=args.batch_size,
        pyfeat_num_workers=args.pyfeat_num_workers, frame_workers=args.frame_workers,
        smoothing_workers=args.smoothing_workers, video_qc_workers=args.video_qc_workers,
        stems=tuple(args.stem),
    )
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
    if sys.platform == "darwin":
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    ffmpeg = resolve_ffmpeg_bin(args.ffmpeg_bin)
    if ffmpeg:
        configure_ffmpeg_environment(env, ffmpeg)
    elif sys.platform == "darwin":
        parser.error("Install shared FFmpeg with 'brew install ffmpeg@8' or set --ffmpeg-bin.")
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
        "selected_stems": sorted(args.stem),
        "device": None if args.raw_qc_only else args.device,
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
