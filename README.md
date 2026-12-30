# FELT facial motion from RAVDESS

This repository contains the code, settings and tests to reproduce the Facial Expression and Landmark Tracking (FELT) dataset on macOS and Windows. FELT adds frame-by-frame measurements of facial movement to the [Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)](https://zenodo.org/records/1188976).

In RAVDESS, 24 actors perform two sentences with different emotions and levels of intensity. FELT uses Py-Feat to estimate facial landmark positions, head pose, gaze and facial action unit scores. Researchers can use these measurements to compare when an actor raises their eyebrows in spoken and sung versions of the same sentence. Video overlays show how closely the tracked points follow the actor’s face.

FELT covers 2,452 audiovisual recordings (1,440 speech and 1,012 song) and 299,854 frames. For each recording, the pipeline generates raw and smoothed CSV files with one row per frame, plus seven visualization videos. It also checks data quality and packages the dataset for sharing.

## Use the released data

Download [FELT v2 from Zenodo](https://zenodo.org/records/25732524) for the raw and smoothed motion CSVs, visualization videos and data dictionary.

The [worked Python example](docs/WORKED_EXAMPLE.md) shows how to load a trial, select experimental conditions and reconstruct facial motion over time. You only need `02_smoothed_motion.zip` to follow the example.

Each row in the raw and smoothed motion ZIPs includes the seven RAVDESS factors (`Modality`, `Channel`, `Emotion`, `Intensity`, `Statement`, `Repetition` and `Actor`) and `Time` in seconds from the first source frame. Match rows across the two datasets using `input` and `frame`. For example, `Emotion = Happy` describes the actor's assigned condition. The separate `Happy` score estimates the expression in an individual frame.

For details, see the [processing methods](docs/DATASET_PROCESSING_WRITEUP.md), [data dictionary](DATA_DICTIONARY.md), [raw-motion QC measures](docs/RAW_MOTION_QC.md) and [validation record](docs/REPRODUCIBILITY_VALIDATION.md).

## Reproduce the dataset

The reference build used Apple Silicon with Metal (MPS) tracking. All platforms use the same approved smoothing cutoffs.

Keep source videos, generated data, QC reports, archives and manuscript supplements outside version control. The default working directory for these files is `01_data/`, which Git ignores.

Apple Silicon users can follow the [macOS setup and four-trial pilot](docs/MACOS.md).
Use native Python 3.12 and run `brew install uv ffmpeg@8 libomp` to install the
macOS prerequisites. Existing RAVDESS originals in numeric actor directories
can be read in place with `--input-root`.

Run from the repository root with `uv`, Git, FFmpeg and `ffprobe` installed. Use Python 3.12 on Apple Silicon, as shown below. On Windows use `--python 3.11` for the tested CUDA environment. TorchCodec on Windows requires a shared FFmpeg 4–8 installation. Set `FFMPEG_DIR` to the directory containing `ffmpeg.exe`, `ffprobe.exe` and `avcodec-*.dll`, or supply it with `--ffmpeg-bin`. See [environment troubleshooting](TROUBLESHOOTING.md).

```powershell
uv sync --project 02_code --frozen --python 3.12
uv run --project 02_code --frozen python -m pytest 02_code/tests -q -p no:cacheprovider -o pythonpath=src
```

For a new checkout, download and prepare the input videos once. The helper fetches the actor archives from the [RAVDESS source record](https://zenodo.org/records/1188976), extracts into `01_data/01_input/Actor_XX/`, and validates 4,904 MP4s. Actor 18 contributes speech only. Use `--skip-download` if the ZIPs are already in `01_data/00_downloads/ravdess/`. If all MP4s are already restored, proceed directly to the timed run. Its first step validates the inputs.

```powershell
uv run --project 02_code --frozen python 02_code/src/tools/prepare_ravdess_inputs.py
```

Choose a new output directory. Preview the commands, then start the full run. The commands below use the downloader's input location and the platform default (CPU on macOS, CUDA on Windows). To reproduce the Mac release, add `--device mps` to both commands or follow the [full MPS example](docs/MACOS.md#run-and-verify-the-full-corpus). Use `--input-root` for an existing video collection. For parallel CPU tracking, pass `--device cpu --tracking-workers N`.

```powershell
uv run --project 02_code --frozen python 02_code/src/run_release.py --output-root 01_data/release_run --plan
uv run --project 02_code --frozen python 02_code/src/run_release.py --output-root 01_data/release_run
```

The runner performs extraction, decodes source videos for QC, preserves the pre-correction reports, applies the one reviewed repair, audits corrected data, smooths trajectories, renders seven views per trial, decodes each output video, estimates cutoff distributions for QC, writes the eight-sheet Supplemental 3 workbook, and builds three verified archives. A failed command stops the sequence. For individual commands, existing output trees, or recovery after interruption, see the [stage-by-stage pipeline](PIPELINE.md).

## Generate quality control

A full release run generates QC automatically. To regenerate post-correction raw-motion QC for an existing output directory, point the command at the parent of `01_raw_motion/`. This requires the matching source MP4s. Use `--input-root` if they are outside the default location.

```powershell
uv run --project 02_code --frozen python 02_code/src/run_release.py --raw-qc-only --output-root 01_data/release_run
```

| Evidence under the output root | What to use it for |
| --- | --- |
| `qc/ravdess_input_summary.json` | Verify the selected speech and song inventories. |
| `qc/pyfeat_v2_pre_correction/` and `qc/missing_value_correction_audit.csv` | Document the original failure and the repair of frame 36 in one Actor 10 song trial. A fresh extraction supplies the pre-correction evidence. |
| `qc/pyfeat_v2_post_correction/qc_summary.json` | Verify 2,452 CSVs, 299,854 rows, zero missing/infinite cells, and 2,452 matches to decoded source lengths. |
| `qc/raw_motion_report/` | Find overall and per-actor gate counts, any failures, continuous-value statistics, out-of-frame details and two overview plots. A passing failures CSV has only a header. |
| `qc/au_binary_histograms/` and `qc/blendshape_histograms/` | Inspect score distributions, reusable bin counts and range checks. |
| `qc/challis_smoothing/` | Inspect smoothing settings, signal agreement and AU/blendshape clipping. The separate `gaze_angle_corrections.csv` records each negative smoothed magnitude set to zero. |
| `qc/visualization_outputs_summary.json` | Verify 17,164 decoded MP4s across all seven views. |

The reference Mac audit found out-of-frame landmark or mesh x/y coordinates in 86 trials and 2,853 distinct frames (0.95%). The pipeline retained those trials. For the combined counts, count the rows and sum `flagged_frames` in `qc/raw_motion_report/out_of_frame_files.csv`. Summing the separate landmark and mesh counts would double-count overlapping frames. See [bounds, units and per-tool commands](docs/RAW_MOTION_QC.md).

### Generate Supplemental 3

A new full run generates `05_supplemental/Supplemental_3_QC.xlsx` after video verification. The cutoff audit uses the `--smoothing-workers` setting. Subset builds and `--raw-qc-only` skip the audit and workbook. Neither the dataset ZIPs nor the optional `paper_qc.zip` includes the workbook.

To generate the workbook separately for an existing full timed run, use its output directory in both commands below. Skip the first command when matching estimates and summaries already exist. Use `--overwrite` on the second command only to replace an existing workbook.

```powershell
uv run --project 02_code --frozen python 02_code/src/tools/estimate_challis_cutoffs.py --input-root 01_data/release_run/01_raw_motion --qc-root 01_data/release_run/qc/cutoff_estimation --log-file 01_data/release_run/logs/supplemental_cutoffs.log --include-action-units --include-blendshapes --corpus-type full --workers 12
uv run --project 02_code --frozen python 02_code/src/tools/generate_supplemental_qc.py --output-root 01_data/release_run
```

The estimator writes `cutoff_summary.csv` (78 signals) and `cutoff_stratified_summary.csv` (3,120 signal-by-group rows) in `qc/cutoff_estimation/`. The latter covers channel, actor, emotion, intensity, statement and repetition. Keep the accompanying `master_cutoffs.json` with the summaries to identify the inputs and settings. These estimates use the release search grid of 1–12 Hz in 0.25 Hz steps. They can differ from the approved cutoffs in `02_code/config/master_cutoffs_v2.json`. Neither command changes the approved configuration, smoothed data, videos or release archives.

The workbook generator reads the full pre- and post-correction audits, raw tracking files, smoothing reports, video checks and release timing record. It checks that the inputs and applied configuration match the run and verifies the bounds of valence, arousal and gaze angle. Use `--output` to choose another workbook path. A fresh run reports its own device, dates, code revision and measurements. Numerical results may vary across hardware.

| Sheet | Contents |
| --- | --- |
| Summary | Trial and frame counts, diagnostics, face detection confidence, actor totals and smoothing agreement. |
| all tracked, actor, speech_song | Frame-weighted descriptive statistics for 82 measures overall, by actor and by vocal channel. |
| Extraction coverage | Completeness, range checks and image boundary counts. |
| Tracking exceptions | One row per trial with any diagnostic. Multiple diagnostics may overlap and do not imply exclusion. |
| Smoothing validation | Medians of within-trial statistics by family and channel, score clipping counts and the frame-level gaze correction audit. |
| Cutoff distributions | Applied cutoffs beside newly estimated distributions overall, for speech and for song. |

## Machine configuration and runtime

The December 25–26, 2026 (UTC) Mac build took 7 h 55 min 15 s from input validation through archive verification. This includes 5 h 12 min 22 s for tracking and 2 h 10 min 56 s for video rendering. Installation and the RAVDESS download are separate.

| Component | Reference build |
| --- | --- |
| Platform | macOS 27.3.1, Apple Silicon (arm64), MPS |
| Runtime | Python 3.12.13, Py-Feat 2.0.3, PyTorch 2.13.0, TorchVision 0.28.0, TorchCodec 0.14.0, FFmpeg 8.1.3 |
| Tracking | One MPS worker, batch size 1, zero Py-Feat loader workers |
| Other stages | 8 frame-count workers, 12 smoothing and cutoff workers, 8 render workers, 16 video-QC workers |

`logs/release_timing.json` records the initial run at `8c6e120`. A later smoothing run at `3e27f02` set one negative gaze magnitude to zero and refreshed the affected outputs. Its time is separate. Current builds apply the correction automatically. The [December 19 Windows/CUDA timings](docs/RELEASE_RUN_20261219.md) describe an earlier build.

## Outputs for analysis and sharing

| Output directory | Contents |
| --- | --- |
| `01_raw_motion/{speech,song}/Actor_XX/` | Raw Detectorv2 CSVs with the original saved index, a separate zero-based `frame` field, and portable video references. |
| `02_smoothed_motion/{speech,song}/Actor_XX/` | Filtered motion CSVs with a single `frame` in the first column. The redundant saved index is omitted. |
| `03_smoothed_video/felt_visualization_set/{speech,song}/` | AU heatmap, blendshape heatmap, AU-driven mesh animation, and contour/tessellation versions of both landmark-only and source-overlay videos. |
| `04_release_archives/` | `01_raw_motion.zip`, `02_smoothed_motion.zip`, `03_smoothed_video.zip`, `release_manifest.json`, and `SHA256SUMS.txt`. |
| `05_supplemental/` | `Supplemental_3_QC.xlsx` for the manuscript, generated locally on full runs. |

Stage 5 adds the [eight analysis columns](DATA_DICTIONARY.md#ravdess-factors-and-frame-time) during packaging. The working CSVs in `01_raw_motion/` and `02_smoothed_motion/` retain their original layout for smoothing and QC.

Zenodo hosts the three ZIPs, release manifest, checksums and a data dictionary. The checksums cover the three ZIPs. Keep `qc_evidence_paths.json` local because it contains absolute paths. For a collaborator, optionally build `04_release_archives/paper_qc.zip` after packaging. It collects the audits, diagnostic plots, smoothing evidence, video QC, timings, manifest and checksums from the same build.

```powershell
uv run --project 02_code --frozen python 02_code/src/tools/package_paper_qc.py --output-root 01_data/release_run
```

The CSV `input` field uses the portable `Actor_XX/filename.mp4` convention. FELT resolves that reference against either `Actor_XX/` or `XX/` under the input root. Point media-reading analyses at a local copy of the source recordings. Inputs, generated data, and archives live under the Git-ignored `01_data/` tree. The [pipeline guide](PIPELINE.md) also lists optional speech/song downloads.

Positive Detectorv2 roll tilts towards the subject's right. In the corrected four landmark views, positive pure roll lifts the red axis towards the viewer's upper right. The correction affects the colored axes on the two landmark-only and two landmark-overlay videos. It changes no pose measurements. For an older output tree, regenerate stage 3 and stage 4 with `--overwrite` before rebuilding archives with `--overwrite`.

## Script layout

| Under `02_code/` | Purpose |
| --- | --- |
| `src/run_release.py`, `src/1_*.py` through `src/5_*.py` | Timed workflow and independently runnable production stages. |
| `src/tools/` | Input preparation, release rendering and packaging, QC, cutoff estimation and manuscript workbook generation. |
| `src/utils/`, `config/` | Shared processing code, reviewed correction manifest, and approved smoothing cutoffs. |
| `src/experimental/`, `src/legacy/` | Profiling, exploratory analyses, old renderers, and historical run helpers. |

See the [reproducibility contract](REPRODUCIBILITY.md) for the scientific profile, numerical tolerances, and acceptance criteria.
