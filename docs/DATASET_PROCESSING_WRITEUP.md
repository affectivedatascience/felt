# FELT dataset processing write-up

## Scope and reproducibility

FELT v2 pairs each full audiovisual RAVDESS speech or song trial with one raw
tracking CSV, one smoothed CSV and seven visualization videos. In this release,
raw means the unsmoothed measurements after one documented repair. The
pre-repair audit preserves the original error.

The reference build used Apple Silicon and PyTorch's Metal Performance
Shaders (MPS) backend on December 25–26, 2026 (UTC). The initial timed run
used revision `8c6e120`. A subsequent smoothing run at `3e27f02` applied the
gaze correction described below. Its QC and smoothed archive replace the
corresponding initial results. The original timing record covers the initial
run only. The figures below describe the corrected release.

Follow the [production pipeline](../PIPELINE.md) and [Apple Silicon
guide](MACOS.md) for installation and commands. To reproduce the reference
device selection, pass `--device mps` to `run_release.py`. Windows CUDA and
CPU runs use the same approved cutoffs. Numerical tracking results may vary
across devices.

## Dataset selection and organization

The downloader installs RAVDESS under `01_data/01_input/Actor_XX/`. The
reference build read existing originals in numeric actor folders (`01/`
through `24/`) via `--input-root`. Both layouts work without changing the
originals. Extraction and source-background rendering require the source
MP4s, which are distributed separately from FELT.

RAVDESS filenames encode seven fields in order.

```text
modality-vocal_channel-emotion-intensity-statement-repetition-actor
```

Of 4,904 source MP4s, the pipeline selected the 2,452 full audiovisual
recordings (modality `01`). The remaining 2,452 video-only recordings
(modality `02`) stayed in the input directory. Actor 18 contributed speech only.

| Channel | Actors | Trials | Decoded frames |
| --- | ---: | ---: | ---: |
| Speech | 24 | 1,440 | 159,222 |
| Song | 23 | 1,012 | 140,632 |
| Combined | 24 | 2,452 | 299,854 |

The timed runner writes the following tree under the chosen `--output-root`.

```text
<output-root>/
├── 01_raw_motion/{speech,song}/Actor_XX/*.csv
├── 02_smoothed_motion/{speech,song}/Actor_XX/*.csv
├── 03_smoothed_video/felt_visualization_set/{speech,song}/
│   ├── AU_animation/<view>/Actor_XX/*.mp4
│   ├── Landmark_only/<view>/Actor_XX/*.mp4
│   └── Landmark_overlay/<view>/Actor_XX/*.mp4
├── 04_release_archives/
├── 05_supplemental/Supplemental_3_QC.xlsx
├── logs/
└── qc/
```

## Processing overview

[`run_release.py`](../02_code/src/run_release.py) coordinates the five
numbered scripts under `02_code/src/` and the QC tools between them.

| Stage | Script | Processing and checks |
| --- | --- | --- |
| 1 | `1_extract_raw_tracking.py` | Validate the input inventory, extract features and audit the original CSVs against decoded source frames. |
| 2 | `2_fill_missing_values.py` | Apply the reviewed repair if needed, repeat the audit and summarize raw values and coordinates. |
| 3 | `3_clean_signals.py` | Apply approved cutoffs, record clipping and compare raw and smoothed signals. |
| 4 | `4_generate_visualizations.py` | Render seven views per trial and verify every video by decoding it. |
| Full-run QC | `tools/estimate_challis_cutoffs.py` and `tools/generate_supplemental_qc.py` | Re-estimate cutoffs from corrected raw data for comparison and build Supplemental 3. |
| 5 | `5_package_release.py` | Check inventories and QC summaries, add trial labels and time to each exported CSV, verify the three archives and write checksums. |

The reference run used eight workers for source frame counts, 12 for
smoothing and cutoff estimation, eight for rendering and 16 for video QC.

## 1. Raw motion extraction

The reference environment used Python 3.12.13, Py-Feat 2.0.3, PyTorch
2.13.0, TorchVision 0.28.0, TorchCodec 0.14.0 and FFmpeg 8.1.3. Py-Feat
`Detectorv2` ran with one MPS worker, one frame per batch and zero Py-Feat
loader workers. The MPS adapter uses CPU reflection padding for face crops.
The detector used 1,280 × 720 pixel frames, the ArcFace identity model, a
face detection threshold of 0.83 and an identity threshold of 0.8. Batch
size one preserved the one-row-per-decoded-frame correspondence in all
2,452 trials.

Each raw working CSV has 2,184 columns, including the saved row index and metadata.
The [data dictionary](../DATA_DICTIONARY.md) defines the face box and
confidence score, 68 two-dimensional landmarks, 478 three-dimensional mesh
vertices, head pose, gaze, 20 Action Units (AUs), seven emotions, valence,
arousal, 52 blendshapes, 512 identity features and identity label.

The `input` column uses a portable `Actor_XX/filename.mp4` reference in both
input layouts. Stage 3 verifies that the saved index matches the zero-based
`frame` field and removes the redundant index. The smoothed working tables have
2,183 columns with `frame` first.

## 2. QC during and after extraction

### Frame and schema integrity

All 2,452 CSVs matched the decoded source lengths. The audit found no schema
mismatches, missing required columns, infinite numeric values, invalid or
duplicate frame indices, frame gaps or non-monotonic steps. Container
metadata disagreed with the decoded counts for 832 trials. The pipeline
used the decoded lengths for all comparisons.

### Identity and image boundaries

The detector assigned more than one identity label over time in 1,124 trials
(45.84%), with a maximum of 13 labels in one recording. A change of label
alone cannot establish that several people appeared in the frame. The
current extraction retained a single row per frame. The historical removal
of 125 duplicate rows in 24 files concerned the older Py-Feat 0.6.2 dataset.

In the corrected raw tables, landmark or mesh x/y coordinates fell outside
the image in 86 trials and 2,853 distinct frames (0.95% of all frames). The
check compares x and y with zero and the recorded width and height, excludes
mesh depth and counts a frame only once across both families. The pipeline
retained these finite values. Diagnostics can overlap within a trial.

## 3. Missing-value handling

The pre-correction audit found one incomplete row at zero-based frame 36 in
`song/Actor_10/01-02-05-01-01-01-10.csv`. The row retained its metadata but
contained 2,177 blank model outputs and a zero `FaceScore`.

Stage 2 follows the [reviewed repair
manifest](../02_code/config/missing_value_corrections_v2.csv). For this
recording it copied the model outputs from frame 35, including the face
score, preserved the frame 36 metadata and verified the copied values.
The second audit found zero missing or infinite numeric cells. The CPU and
MPS workflows also accept a complete detection at the reviewed frame on
a fresh extraction and record that outcome in the repair audit.

## 4. Data-driven smoothing

### Calibration and application

The [approved configuration](../02_code/config/master_cutoffs_v2.json)
comes from the full corrected Mac MPS corpus. The calibration used the
residual-autocorrelation procedure described by Challis (1999). Candidate
final cutoffs ranged from 1 to 12 Hz in 0.25 Hz steps. For each trajectory
the estimator minimized the sum of squared autocorrelations of the raw
minus filtered residual at lags 1 through 10. It excluded non-finite,
near-constant, degenerate and search-boundary estimates.

For each geometric family, the estimator took the median of valid coordinate
estimates within a trial, then the median across valid trials. Each AU and
blendshape received an individual cutoff. A geometric trial estimate
required at least half of the family's coordinates to be valid. An overall
cutoff required valid estimates from at least half of the trials. Sharing a
cutoff across a geometric family keeps the filtering consistent across its
coordinates.

| Signal family | Applied cutoff |
| --- | ---: |
| Face mesh | 5.00 Hz |
| 68-point landmarks | 5.00 Hz |
| Head rotation | 3.75 Hz |
| Head translation | 3.25 Hz |
| Eye gaze | 3.50 Hz |
| Face bounding box | 3.25 Hz |

The August 2026 calibration used 3.75 Hz for the mesh and landmarks.
Stage 3 uses the approved Mac settings above on all platforms. It filters
at the configured nominal sampling frequency of 29.97 Hz with
`scipy.signal.sosfiltfilt`. A second-order Butterworth filter applied
forward and backward gives zero phase and an effective fourth-order
magnitude response. The design frequency accounts for both passes so
the reported cutoff is the final −3 dB frequency.

The full runner performs a separate cutoff audit after video verification.
All 78 overall median estimates from the reference run matched the applied
settings. The audit leaves the configuration and smoothed outputs unchanged.

### Post-filter corrections

Filtering moved 446,643 of 21,589,488 AU and blendshape values (2.07%)
outside [0, 1] across 71 of 72 columns. Stage 3 clipped 429,629 values
below zero and 17,014 above one. The largest excursions below and above
the limits were 0.0822 and 0.0686, respectively.

Stage 3 filters gaze pitch, yaw and angular displacement independently.
As a result, the smoothed displacement can differ from the magnitude
derived from smoothed pitch and yaw. Stage 3 sets negative filtered
`gaze_angle` values to zero and preserves signed pitch and yaw. This
affected one of 299,854 frames. In `speech/Actor_13/01-01-02-02-02-01-13.csv`,
frame 73 changed from −0.00093523 radians to zero. The gaze audit records
this correction separately from AU and blendshape clipping.

### Smoothing validation

All 2,452 trials completed smoothing without processing errors. For each
metric, QC uses the median across trajectories within a trial and then the
median across trials, giving each trial equal weight. Across the six
geometric families, median Pearson correlations ranged from 0.9663 to
0.9996, normalized RMSE from 0.0091 to 0.0813 and first-difference RMS
ratios from 0.4553 to 0.9095. RMSE is normalized by the raw 95th–5th
percentile range. A first-difference RMS ratio below one indicates less
frame-to-frame movement after filtering.

Supplemental 3 also reports the smoothed-to-raw power ratio above 10 Hz.
The calculation uses an unwindowed Fourier transform of each full clip.
Differences between the first and last samples can influence this ratio,
so it does not directly measure filter attenuation.

## 5. Visualization videos

Stage 4 renders seven H.264 MP4 files per trial at 30 frames per second,
with one output frame per CSV row. The AU heatmap, blendshape heatmap and
AU-driven mesh animation use 720 × 720 pixels. The other four views use
1,280 × 720 pixels and show contours or tessellation on a blank background
or over the original video.

The overlay views require the source recordings. The renderer draws gaze
arrows from `gaze_pitch` and `gaze_yaw`, so the scalar gaze correction
leaves the videos unchanged. Positive pure roll raises the red axis
towards the viewer's upper right and points the downward green axis
towards the viewer's right.

All 17,164 videos passed decoded frame count, codec, dimension and frame
rate checks, with 2,452 videos per view.

## 6. Released CSVs

Stage 5 inserts eight fields immediately after the first column in each
exported table. The seven RAVDESS labels follow the original filename
order. The eighth field is the numeric `Time` column.
The archived raw and smoothed CSVs contain 2,192 and 2,191 columns,
respectively. The working tables used for calibration, smoothing and QC
remain unchanged.

For synchronization with the original RAVDESS recording, `Time` gives
elapsed seconds at the source rate of `30000/1001` frames per second.
The visualization videos play at 30 frames per second. Use the zero-based
`frame` index to locate the same image in a visualization. See the
[data dictionary](../DATA_DICTIONARY.md#ravdess-factors-and-frame-time)
and [worked example](WORKED_EXAMPLE.md).

## 7. Provenance and evidence artifacts

Paths in this table are relative to the full run's output directory.

| Evidence | Location |
| --- | --- |
| Original run revision, environment, commands and timing | `logs/release_timing.json` |
| Input inventory and validation | `qc/ravdess_input_manifest.csv`, `qc/ravdess_input_summary.json` |
| Original extraction, repair and corrected checks | `qc/pyfeat_v2_pre_correction/`, `qc/missing_value_correction_audit.csv`, `qc/pyfeat_v2_post_correction/` |
| Descriptive statistics and diagnostic counts | `qc/raw_motion_report/` |
| Smoothing revision, configuration and agreement | `qc/challis_smoothing/smoothing_run_manifest.json`, `qc/challis_smoothing/smoothing_validation.csv` |
| Score clipping and gaze audit | `qc/challis_smoothing/clipping_summary.csv`, `qc/challis_smoothing/gaze_angle_corrections.csv` |
| Video checks | `qc/visualization_outputs.csv`, `qc/visualization_outputs_summary.json` |
| Cutoff audit | `qc/cutoff_estimation/video_cutoff_estimates.csv`, `qc/cutoff_estimation/cutoff_summary.csv`, `qc/cutoff_estimation/cutoff_stratified_summary.csv`, `qc/cutoff_estimation/master_cutoffs.json` |
| Eight-sheet manuscript workbook | `05_supplemental/Supplemental_3_QC.xlsx` |

Stage 5 writes the raw motion, smoothed motion and video ZIPs under
`04_release_archives/`. The accompanying `release_manifest.json` and
`SHA256SUMS.txt` describe those three archives. After a completed run,
`tools/package_paper_qc.py` can collect selected evidence in a separate
`paper_qc.zip`. Keep `qc_evidence_paths.json` local because it contains
machine-specific paths. Supplemental 3 accompanies the manuscript separately.

## Related technical records

- [Repository README](../README.md)
- [Canonical production pipeline](../PIPELINE.md)
- [Reproducibility contract](../REPRODUCIBILITY.md)
- [Validation record](REPRODUCIBILITY_VALIDATION.md)
- [Processing history](../HISTORY.md)
- [Troubleshooting](../TROUBLESHOOTING.md)
- [Py-Feat v2 extraction QC](PYFEAT_V2_QC.md)
- [Challis smoothing procedure](CHALLIS_SMOOTHING_PROCEDURE.md)
- [FELT v2 data dictionary](../DATA_DICTIONARY.md)
- [Historical Py-Feat 0.6.2 column semantics](archive/OUTPUT_COLUMN_SEMANTICS_PYFEAT_062.md)
