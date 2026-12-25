# FELT facial motion from RAVDESS

FELT pairs each full audiovisual RAVDESS speech or song trial with a raw Py-Feat tracking table, a smoothed motion table, and seven visualization videos. The reference corpus contains **2,452 trials** (1,440 speech and 1,012 song) and **299,854 decoded frames**. Each CSV row corresponds to one source frame.

For the paper, start with the [processing methods](docs/DATASET_PROCESSING_WRITEUP.md), [data dictionary](DATA_DICTIONARY.md), and [raw-motion QC measures](docs/RAW_MOTION_QC.md). Historical full-corpus results and the two-trial reproduction are dated in the [validation record](docs/REPRODUCIBILITY_VALIDATION.md).

This repository contains the generators, tests, documentation and versioned inputs needed to reproduce FELT. Keep source videos, generated data, QC reports, archives and manuscript supplements outside version control. The default working directory for these files is `01_data/`, which Git ignores. The supplements accompany the *Data in Brief* manuscript.

## Reproduce the dataset

**Apple Silicon** users can follow the [macOS setup and four-trial pilot](docs/MACOS.md).
Use native Python 3.12 and Homebrew `ffmpeg@8`. Existing RAVDESS originals
in numeric actor directories can be read in place with `--input-root`.

Run these commands from the repository root. Install `uv`, Git, and FFmpeg with `ffprobe`. On Windows, TorchCodec needs the DLLs from a **shared FFmpeg 4–8** installation. Set `FFMPEG_DIR` to the directory containing the matching `ffmpeg.exe`, `ffprobe.exe`, and `avcodec-*.dll`, or supply that directory with `--ffmpeg-bin`. The lockfile selects Py-Feat 2.0.3, PyTorch 2.13, TorchVision 0.28 and TorchCodec 0.14. [Environment troubleshooting](TROUBLESHOOTING.md)

```powershell
uv sync --project 02_code --frozen
uv run --project 02_code --frozen python -m pytest 02_code/tests -q -p no:cacheprovider -o pythonpath=src
```

For a new checkout, download and prepare the input videos once. The helper fetches the actor archives from the [RAVDESS source record](https://zenodo.org/records/1188976), extracts into `01_data/01_input/Actor_XX/`, and validates 4,904 MP4s. Actor 18 contributes speech only. Use `--skip-download` if the ZIPs are already in `01_data/00_downloads/ravdess/`. If all MP4s are already restored, proceed directly to the timed run. Its first step validates the inputs.

```powershell
uv run --project 02_code --frozen python 02_code/src/tools/prepare_ravdess_inputs.py
```

Choose a new output directory. Preview the exact command sequence, then start the full run. For alternate source videos, pass `--input-root` to both commands. Tracking defaults to CPU on macOS and CUDA elsewhere. Select `--device mps` for Apple Metal or `--device cpu --tracking-workers N` for parallel CPU extraction.

```powershell
uv run --project 02_code --frozen python 02_code/src/run_release.py --output-root 01_data/release_run --plan
uv run --project 02_code --frozen python 02_code/src/run_release.py --output-root 01_data/release_run
```

The runner performs extraction, decodes source videos for QC, preserves the pre-correction reports, applies the one reviewed repair, audits corrected data, smooths trajectories, renders seven views per trial, decodes each output video, estimates cutoff distributions for QC, writes the eight-sheet Supplemental 3 workbook, and builds three verified archives. A failed command stops the sequence. For individual commands, existing output trees, or recovery after interruption, see the [stage-by-stage pipeline](PIPELINE.md).

## Generate quality control

A full release run generates QC automatically. To regenerate **post-correction raw-motion QC** for an existing output directory, point the command at the parent of `01_raw_motion/`. This requires the matching source MP4s. Use `--input-root` if they are outside the default location.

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
| `qc/challis_smoothing/` | Inspect the smoothing manifest, errors, clipping counts and signal fidelity. |
| `qc/visualization_outputs_summary.json` | Verify 17,164 decoded MP4s across all seven views. |

The historical raw audit found out-of-frame landmark or mesh x/y coordinates in 90 trials and 2,895 distinct frames. These are diagnostics for reviewing coordinates near the image boundary. Counts use the dimensions on each row and exclude mesh depth. For the counts from your own run, filter `qc/raw_motion_report/raw_extraction_qc_counts.csv` to `scope=overall`. See [bounds, units and per-tool commands](docs/RAW_MOTION_QC.md).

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
| Smoothing validation | Medians of within-trial statistics by family and channel, plus clipping counts. |
| Cutoff distributions | Applied cutoffs beside newly estimated distributions overall, for speech and for song. |

## Machine configuration and runtime

The full run started on December 19, 2026 and used **36,608.545 seconds of active runtime**, including the repeated frame audit and the stopped two-worker render. The final videos were regenerated with eight workers. The per-stage record also reports the interruption and calendar elapsed time. [Per-stage timings and QC](docs/RELEASE_RUN_20261219.md)

| Component | December 2026 workstation |
| --- | --- |
| OS | Windows 11 Home 26H2, build 26300.10251 |
| CPU and RAM | AMD Ryzen 7 9700X, 8 cores / 16 threads, 31.16 GiB of OS-visible physical memory |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16,303 MiB reported VRAM, driver 617.42 |
| Runtime | Python 3.11.15, uv 0.13.7, Py-Feat 2.0.3, PyTorch 2.13.0+cu130, CUDA 13.0, TorchCodec 0.14.0+cu130, shared FFmpeg 8.0.1 |
| Execution | 1 extraction worker, batch size 1, 0 Py-Feat loader workers, 12 smoothing workers, 8 rendering workers, 16 video-QC workers |

The timed runner uses eight concurrent visualization trials. Set `--render-workers N` to change the render pool size on another machine.

The runner writes per-command elapsed seconds, the Git revision, and the full elapsed time to `logs/release_timing.json`. Timing starts before input validation and ends after archive verification. Dependency installation and the initial RAVDESS download are separate.

The December 19 full-corpus **extraction** took **7,963.751 s** (2 h 12 min 43.751 s) for all 2,452 trials with one CUDA worker. All 299,854 CSV rows matched the decoded source lengths. In 832 MP4s the container metadata reported one extra frame. The decoded-frame audit records these as diagnostics.

Two earlier timings provide context. The July 2026 extraction logs span **1 h 45 min 58.166 s** across three concurrent shards (2,445 CSVs written and 7 reused). The August smoothing manifest recorded **95.783037 s** for 2,452 files with 12 workers, including filtering and QC aggregation. Each measurement covers its own stage.

On the December workstation, the seven-view renderer took **34.506 s** for the 98-frame speech trial `01-01-01-01-01-01-01` with one render worker while the full extraction was active. All seven files passed independent decoded-frame and stream checks.

## Outputs for analysis and sharing

| Output directory | Contents |
| --- | --- |
| `01_raw_motion/{speech,song}/Actor_XX/` | Raw Detectorv2 CSVs with the original saved index, a separate zero-based `frame` field, and portable video references. |
| `02_smoothed_motion/{speech,song}/Actor_XX/` | Filtered motion CSVs with a single `frame` in the first column. The redundant saved index is omitted. |
| `03_smoothed_video/felt_visualization_set/{speech,song}/` | AU heatmap, blendshape heatmap, AU-driven mesh animation, and contour/tessellation versions of both landmark-only and source-overlay videos. |
| `04_release_archives/` | `01_raw_motion.zip`, `02_smoothed_motion.zip`, `03_smoothed_video.zip`, `release_manifest.json`, and `SHA256SUMS.txt`. |
| `05_supplemental/` | `Supplemental_3_QC.xlsx` for the manuscript, generated locally on full runs. |

For a collaborator analyzing motion, share the two motion ZIPs, manifest, checksums and QC bundle from **one build**. Include the video ZIP for visual review. Build `04_release_archives/paper_qc.zip` after the timed run finishes. It contains the pre/post-correction summaries, repair audit, statistics, diagnostic plots, smoothing evidence, video QC and timing.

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
