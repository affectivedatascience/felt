# FELT dataset processing scripts

This repository contains the Python scripts used to generate the FELT facial-tracking outputs from the RAVDESS audiovisual video files. The pipeline runs Py-Feat on RAVDESS videos, checks missing values, filters and smooths selected tracking columns, generates visualization videos, and packages the final release archives.

FELT v2 covers 2,452 audiovisual trials (1,440 speech and 1,012 song),
299,854 frame rows, and seven visualization products per trial. The repository
tracks the processing code, environment lockfile, and approved correction and
smoothing artifacts. Source videos and generated datasets are stored separately
under `01_data/`, which is excluded from Git.

## Getting started

Install `uv` and an FFmpeg runtime compatible with the locked environment;
Windows extraction requires a shared FFmpeg build (see [Python environment](#python-environment)).
The commands below show the processing stages. For release reproduction, follow
[PIPELINE.md](PIPELINE.md), including pre-correction QC, post-correction QC,
decoded-video validation, and packaging.

```bash
# Setup uv environment
cd 02_code
uv sync --frozen

# 0. Download, extract, prepare, and validate RAVDESS
uv run python src/tools/prepare_ravdess_inputs.py

# 1. Extract raw tracking motion data
uv run python src/1_extract_raw_tracking.py

# 2. Fill missing values
uv run python src/2_fill_missing_values.py

# 3. Clean trajectories
uv run python src/3_clean_signals.py --workers 12

# 4. Generate visualisations
uv run python src/4_generate_visualizations.py --workers 2

# 5. After the QC steps in PIPELINE.md, validate the release inventory
uv run python src/5_package_release.py --dry-run
```

## Repository structure

```text
felt/
├── 01_data/
│   ├── 00_downloads/
│   │   └── ravdess/
│   ├── 01_input/
│   │   ├── Actor_01/
│   │   ├── Actor_02/
│   │   └── ...
│   └── 02_output/
│       ├── 01_raw_motion/
│       ├── 02_smoothed_motion/
│       ├── 03_smoothed_video/
│       ├── 04_release_archives/
│       ├── qc/
│       ├── logs/
│       └── plots/
└── 02_code/
    ├── pyproject.toml
    ├── uv.lock
    └── src/
        ├── 1_extract_raw_tracking.py
        ├── 2_fill_missing_values.py
        ├── 3_clean_signals.py
        ├── 4_generate_visualizations.py
        ├── 5_package_release.py
        ├── experimental/
        ├── tools/
        │   ├── create_release_archives.py
        │   ├── download_ravdess_archives.py
        │   ├── prepare_ravdess_inputs.py
        │   └── plot_raw_smooth.py
        └── utils/
            ├── __init__.py
            ├── ffmpeg_runtime.py
            ├── felt_paths.py
            └── video_rendering.py
```

## Preparing RAVDESS inputs

With `uv` installed, run this single command from the cloned repository root:

```bash
uv run --project 02_code python 02_code/src/tools/prepare_ravdess_inputs.py
```

`uv` sets up the project's Python environment automatically. The script downloads
all RAVDESS speech and song video archives from Zenodo, checks their layout,
extracts them into `01_data/01_input/Actor_XX/`, and validates the complete input
inventory. No separate download, extraction, or validation command is needed.
If you are already in `02_code/`, use the shorter command shown in Getting started.

Successful validation confirms 4,904 MP4s, including the 2,452 full audiovisual
speech/song videos used by FELT v2 (1,440 speech and 1,012 song). Video-only
files are retained but are not selected for FELT processing. Actor 18 has no
song recordings and its song archive is skipped automatically.

Validation checks filenames, actor folders, nonempty files, duplicate filename
stems, and expected counts. It writes `ravdess_input_manifest.csv` and
`ravdess_input_summary.json` under `01_data/02_output/qc/`. The command exits
with an error if preparation or validation fails; it reports inputs ready only
after validation passes. This inventory check does not decode every video.

Downloaded ZIPs are retained in `01_data/00_downloads/ravdess/`. The script is
safe to rerun: existing extracted files are retained when their size and CRC-32
match the archive. A different existing file causes the script to stop unless
`--overwrite` is explicitly supplied. Downloads and extraction use `.part`
files so incomplete files are not mistaken for finished files.

<details>
<summary>Manual download and RAVDESS input structure</summary>

Download the `Video_Speech_Actor_XX.zip` and `Video_Song_Actor_XX.zip`
archives from the [RAVDESS Zenodo record](https://zenodo.org/records/1188976)
for actors 01–24, excluding the nonexistent Actor 18 song archive.

To let FELT extract and validate manually downloaded ZIPs, place them in
`01_data/00_downloads/ravdess/` and run from the repository root:

```bash
uv run --project 02_code python 02_code/src/tools/prepare_ravdess_inputs.py --skip-download
```

Alternatively, extract the ZIPs yourself, merging speech and song files into
each actor folder. Retain both full audiovisual and video-only MP4s so the
complete inventory passes validation:

```text
01_data/01_input/
├── Actor_01/
├── Actor_02/
├── ...
└── Actor_24/
```

Then validate the manually prepared input from the repository root:

```bash
uv run --project 02_code python 02_code/src/tools/validate_ravdess_inputs.py
```

Each RAVDESS filename contains seven hyphen-separated fields:

```text
modality-vocal_channel-emotion-intensity-statement-repetition-actor
```

Relevant fields:

```text
modality:      01 = full audiovisual, 02 = video-only, 03 = audio-only
vocal channel: 01 = speech, 02 = song
```

For downloads only, the standalone helper remains available:

```bash
uv run --project 02_code python 02_code/src/tools/download_ravdess_archives.py
```

</details>

## Python environment

This project uses `uv` for Python environment management. The project file is
located in `02_code/pyproject.toml`, and the resolved environment is recorded
in `02_code/uv.lock`.
The Py-Feat 2 environment requires Python 3.11-3.13.

From the repository root:

```bash
cd 02_code
uv sync --frozen
```

All commands below assume you are running from `02_code/`. By default, `uv sync`
creates the project environment at `02_code/.venv/`.
The lockfile installs Py-Feat 2.0.3 with PyTorch 2.13, TorchVision 0.28, and
TorchCodec 0.14 from the CUDA 13.0 PyTorch index.

On Windows, TorchCodec also requires an FFmpeg 4–8 shared build whose
directory contains DLLs such as `avcodec-62.dll`. The static FFmpeg executable
supplied by Scoop or `imageio-ffmpeg` is not sufficient.
One isolated option is:

```powershell
conda create --prefix "$env:LOCALAPPDATA\felt-ffmpeg" -c conda-forge "ffmpeg>=8,<9" -y
$env:FFMPEG_DIR = "$env:LOCALAPPDATA\felt-ffmpeg\Library\bin"
```

For CPU extraction, pass `--device cpu`; no source edit is required. See
[TROUBLESHOOTING.md](TROUBLESHOOTING.md) for CUDA and TorchCodec checks.

Run scripts with:

```bash
uv run python src/<script_name>.py
```

Example:

```bash
uv run python src/1_extract_raw_tracking.py
```

The raw extraction stage uses Py-Feat 2.0.3 `Detectorv2`.

## Pipeline scripts

Run the numbered scripts sequentially from `02_code/`. Run the QC steps in
[PIPELINE.md](PIPELINE.md) between stages and preserve the pre-correction
reports before stage 2 modifies raw data.

### 1. Extract raw tracking

```bash
uv run python src/1_extract_raw_tracking.py
```

This runs Py-Feat on valid full audiovisual RAVDESS speech/song videos and
writes raw CSV tracking files to:

```text
01_data/02_output/01_raw_motion/
├── speech/
│   ├── Actor_01/
│   └── ...
└── song/
    ├── Actor_01/
    └── ...
```

The script skips existing output files by default.

The released CSVs retain the Py-Feat 2.0.3 `Detectorv2` tabular schema and can be loaded for measurement-based Py-Feat analyses. Their `input` values are portable RAVDESS-relative identifiers rather than extraction-machine paths. Py-Feat functions that reopen the original media therefore require these identifiers to be rebased to the user's local RAVDESS directory after loading. Smoothed CSVs retain the same schema but contain FELT-derived filtered measurements; they are not unmodified detector output. See [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) for the complete interoperability and raw-versus-smoothed description.

### 2. Fill missing values

```bash
uv run python src/2_fill_missing_values.py
```

This applies only the versioned corrections listed in
`02_code/config/missing_value_corrections_v2.csv`. It verifies the expected
blank-cell count before replacing the failed model output from the preceding
frame while retaining source/frame metadata, and
writes an audit record. This stage modifies the listed raw file in place under:

```text
01_data/02_output/01_raw_motion/
```

This stage uses forward-fill missing-value handling, no numerical interpolation.
The approved correction targets frame 36 of
`song/Actor_10/01-02-05-01-01-01-10.csv`: all model outputs are copied from
frame 35, including replacing the zero `FaceScore` failure sentinel. See the
[processing methods](docs/DATASET_PROCESSING_WRITEUP.md) for the rationale.

### 3. Clean signals

The normal reproduction path uses the approved cutoff artifact tracked at
`02_code/config/master_cutoffs_v2.json`:

```bash
uv run python src/3_clean_signals.py --workers 12
```

The stage verifies all 2,452 raw files against the artifact's path-independent
size and content manifests before processing. Action Units and blendshapes are
filtered by default in the official release profile.

To reproduce the scientific cutoff-estimation analysis rather than the release
pipeline, run:

```bash
uv run python src/tools/estimate_challis_cutoffs.py \
  --workers 2 --include-action-units --include-blendshapes
```

Review its generated artifact and QC tables under
`01_data/02_output/qc/challis_smoothing/`; re-estimation does not replace the
tracked approved artifact automatically.

This applies group-specific, corrected zero-phase Butterworth filters to face
mesh, 68-point landmarks, head rotation, head translation, gaze, and face-box
trajectories, and independent approved cutoffs to each Action Unit and
blendshape column. Filtering all recoverable families preserves the option to
create a geometry-only derivative later by restoring raw AU and blendshape
columns; obtaining smoothed versions later would require rerunning the filters.

Outputs are written to:

```text
01_data/02_output/02_smoothed_motion/
├── speech/
│   ├── Actor_01/
│   └── ...
└── song/
    ├── Actor_01/
    └── ...
```

### 4. Generate the seven canonical visualization products

```bash
uv run python src/4_generate_visualizations.py --dry-run
uv run python src/4_generate_visualizations.py --workers 2
```

The renderer resumes safely: each trial is generated in private staging,
checked for non-empty files and decoded frame counts, and atomically promoted.
The seven H.264 products are:

1. Action Unit region heatmap;
2. blendshape region heatmap;
3. AU-to-canonical-mesh animation;
4. landmark-only contour mesh;
5. landmark-only tessellation mesh;
6. landmark-overlay contour mesh; and
7. landmark-overlay tessellation mesh.

The two overlay products require the original RAVDESS MP4s under
`01_data/01_input/Actor_XX/`. The other five derive from the smoothed CSVs.
All products are written beneath:

```text
01_data/02_output/03_smoothed_video/felt_visualization_set/
├── speech/
│   ├── AU_animation/
│   ├── Landmark_only/
│   └── Landmark_overlay/
└── song/
    ├── AU_animation/
    ├── Landmark_only/
    └── Landmark_overlay/
```

Each product directory contains `Actor_XX/` subdirectories. Landmark-only
products use `mesh_only_contours` and `mesh_only_tessellation`; overlay
products use `mesh_overlay_contours` and `mesh_overlay_tessellation`.

### Quality control

Run the [raw-motion QC workflow](docs/RAW_MOTION_QC.md) after the approved
correction. It produces acceptance-gate counts, continuous-value statistics,
AU and blendshape histograms, and landmark/mesh out-of-frame diagnostics.
Nonzero out-of-frame counts are review observations and do not fail extraction.
The full raw-corpus check found 90 affected files and 2,895 affected frames,
with 8,866 flagged 68-point coordinate cells and 14,582 flagged mesh x/y cells.
These counts use each row's frame dimensions and exclude mesh z.

Before packaging, independently validate all visualization outputs with:

```bash
uv run python src/tools/qc_visualization_outputs.py --workers 16
```

## Tools

Standalone helper scripts are stored in:

```text
02_code/src/tools/
```

### Download RAVDESS archives

```bash
uv run python src/tools/download_ravdess_archives.py
```

Downloads RAVDESS speech and song video archives into:

```text
01_data/00_downloads/ravdess/
```

For the normal setup path, use `src/tools/prepare_ravdess_inputs.py` instead;
it downloads, extracts, and validates the inputs under `01_data/01_input/Actor_XX/`.

### Plot raw versus smoothed signals

```bash
uv run python src/tools/plot_raw_smooth.py
```

Loads one raw CSV and its matching smoothed CSV, then plots a selected column for inspection. Output plots are written to:

```text
01_data/02_output/plots/
```

### Create release archives

```bash
uv run python src/5_package_release.py --dry-run
uv run python src/5_package_release.py
```

The dry run fails unless the exact canonical inventories are present: 2,452 raw
CSVs, 2,452 smoothed CSVs, and 17,164 MP4s. The full command creates and
verifies three unified release ZIP files:

```text
01_raw_motion.zip
02_smoothed_motion.zip
03_smoothed_video.zip
release_manifest.json
SHA256SUMS.txt
```

Motion archives use maximum ZIP compression. MP4 members are stored without
additional compression. Fixed member timestamps and ordering make repeated
builds deterministic for unchanged inputs; the manifest also records a
path-independent content digest for every component.

Outputs are written to:

```text
01_data/02_output/04_release_archives/
```

For separate speech/song motion downloads, run the optional channel packager
after the same release QC has passed:

```bash
uv run python src/tools/create_motion_channel_archives.py --dry-run
uv run python src/tools/create_motion_channel_archives.py
```

It creates `raw_motion_speech.zip`, `raw_motion_song.zip`,
`smoothed_motion_speech.zip`, and `smoothed_motion_song.zip` in the release
archive directory, alongside `motion_channel_manifest.json` and
`motion_channel_SHA256SUMS.txt`. Member paths retain the component, channel,
and actor folders. These optional archives supplement the three unified ZIPs.

## Documentation

For the exact release command sequence, use [PIPELINE.md](PIPELINE.md). See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the fixed scientific profile,
acceptance counts, provenance requirements, and cross-machine tolerances. The
[data dictionary](DATA_DICTIONARY.md) describes the 2,184-column Detectorv2
schema. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for runtime issues.
The [raw-motion QC guide](docs/RAW_MOTION_QC.md) lists the extraction gates,
continuous-value statistics, generated reports, and exact rerun commands.
The mixed generated logs, QC, previews, and caches are inventoried—without
moving them—in the
[output artifact classification](docs/OUTPUT_ARTIFACT_CLASSIFICATION.md).

## Tests

Run from `02_code/` after `uv sync --frozen`:

```bash
uv run python -m pytest -q -p no:cacheprovider -o pythonpath=src
```

For runtime issues, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Output structure

After running the full pipeline, the output directory should contain:

```text
01_data/02_output/
├── 01_raw_motion/
│   ├── speech/
│   │   ├── Actor_01/
│   │   └── ...
│   └── song/
│       ├── Actor_01/
│       └── ...
├── 02_smoothed_motion/
│   ├── speech/
│   │   ├── Actor_01/
│   │   └── ...
│   └── song/
│       ├── Actor_01/
│       └── ...
├── 03_smoothed_video/
│   └── felt_visualization_set/
│       ├── speech/
│       │   ├── AU_animation/
│       │   ├── Landmark_only/
│       │   └── Landmark_overlay/
│       └── song/
│           ├── AU_animation/
│           ├── Landmark_only/
│           └── Landmark_overlay/
├── 04_release_archives/
│   ├── 01_raw_motion.zip
│   ├── 02_smoothed_motion.zip
│   ├── 03_smoothed_video.zip
│   ├── release_manifest.json
│   └── SHA256SUMS.txt
├── qc/
├── logs/
└── plots/
```

## Logs

Processing logs are written to:

```text
01_data/02_output/logs/
```

Logs are useful for identifying extraction and smoothing errors. The release
manifest and checksums are the authoritative packaging inventory.
