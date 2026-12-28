# FELT v2 production pipeline

For a fresh timed build, follow the [README](README.md#reproduce-the-dataset).
The runner prints every command with `--plan`. The manual commands below use
the default `01_data/02_output/` directory. Step 1 changes into `02_code/`,
where all subsequent commands run. Use a fresh tree to reproduce
pre-correction QC. An already repaired CSV cannot supply that evidence.
On Windows set `FFMPEG_DIR` to the compatible shared build and put the same
directory first on `PATH` for the standalone frame checks.

On Apple Silicon, start with the [macOS setup and pilot](docs/MACOS.md).
Use `--input-root` on the runner or export `FELT_INPUT_DIR` before the
manual stages to read existing numeric actor directories. Skip archive
preparation when using existing MP4s.

## 1. Install and test

```powershell
cd 02_code
uv sync --frozen --python 3.12
uv run python -m pytest -q -p no:cacheprovider -o pythonpath=src
```

The commands above select the Mac reference Python. For the tested Windows
environment select `--python 3.11` at sync time. The [full Mac example](docs/MACOS.md#run-and-verify-the-full-corpus)
uses the timed runner to reproduce the reference settings.

## 2. Prepare and validate inputs

```powershell
uv run python src/tools/prepare_ravdess_inputs.py
uv run python src/1_extract_raw_tracking.py `
  --dry-run `
  --report ../01_data/02_output/logs/extraction_dry_run.csv
```

Use `--skip-download` with `prepare_ravdess_inputs.py` when the archives are
already in `01_data/00_downloads/ravdess/`. The dry run should select 2,452
tasks.

## 3. Extract raw motion

The manual example below uses Windows CUDA. On Apple Silicon, replace
`--device cuda` with `--device mps` for the reference build. For CPU or MPS
add `--allow-complete` to both repair commands in step 5 so a valid fresh
detection at the reviewed frame is retained.

```powershell
uv run python src/1_extract_raw_tracking.py `
  --device cuda --batch-size 1 --workers 1 --pyfeat-num-workers 0
```

Use `--ffmpeg-bin` to choose an explicit installation. Use `--device cpu`
with `--workers N` for parallel CPU tracking. Apple Silicon also supports
`--device mps --workers 1`.

## 4. Run pre-correction QC

```powershell
uv run python src/tools/qc_motion_csv_frame_counts.py `
  --csv-root ../01_data/02_output/01_raw_motion `
  --video-root ../01_data/01_input `
  --count-mode decoded --workers 8 `
  --report ../01_data/02_output/qc/pyfeat_v2_pre_correction/frame_count.csv

uv run python src/tools/qc_pyfeat_v2_extraction.py `
  --csv-root ../01_data/02_output/01_raw_motion `
  --video-root ../01_data/01_input `
  --qc-dir ../01_data/02_output/qc/pyfeat_v2_pre_correction `
  --frame-report ../01_data/02_output/qc/pyfeat_v2_pre_correction/frame_count.csv

uv run python src/tools/qc_missing_values.py `
  --csv-root ../01_data/02_output/01_raw_motion `
  --qc-dir ../01_data/02_output/qc/pyfeat_v2_pre_correction/missing
```

The approved exception is frame 36 of
`song/Actor_10/01-02-05-01-01-01-10.csv`.

## 5. Correct and re-audit raw motion

```powershell
uv run python src/2_fill_missing_values.py --dry-run
uv run python src/2_fill_missing_values.py

uv run python src/tools/qc_pyfeat_v2_extraction.py `
  --csv-root ../01_data/02_output/01_raw_motion `
  --video-root ../01_data/01_input `
  --qc-dir ../01_data/02_output/qc/pyfeat_v2_post_correction `
  --frame-report ../01_data/02_output/qc/pyfeat_v2_pre_correction/frame_count.csv
```

Expected: 2,452 files, 299,854 rows, and no acceptance-gate failures.
Identity-label fragmentation is a diagnostic and does not invalidate extraction.

Generate continuous statistics, out-of-frame diagnostics, and combined counts:

```powershell
uv run python src/tools/qc_raw_motion_continuous_statistics.py
uv run python src/tools/qc_out_of_frame_coordinates.py
uv run python src/tools/qc_summarize_raw_extraction.py `
  --frame-report ../01_data/02_output/qc/pyfeat_v2_pre_correction/frame_count.csv `
  --coordinate-report ../01_data/02_output/qc/raw_motion_report/coordinate_file_summary.csv
```

The combined summary must report zero gate failures. Out-of-frame landmarks
and mesh x/y are non-gating diagnostics. See the
[raw-motion QC guide](docs/RAW_MOTION_QC.md) for plot and histogram commands
and the exact coordinate bounds.

## 6. Smooth signals

```powershell
uv run python src/3_clean_signals.py --workers 12
```

Expect 2,452 smoothed CSVs and no error rows in `smoothing_errors.csv`.
Stage 3 writes the score clipping summaries and a separate
`qc/challis_smoothing/gaze_angle_corrections.csv` audit. The Mac reference
build clipped one negative gaze magnitude to zero.

## 7. Generate and validate videos

```powershell
uv run python src/4_generate_visualizations.py --dry-run --list-pending --workers 8
uv run python src/4_generate_visualizations.py --workers 8
uv run python src/4_generate_visualizations.py --dry-run
uv run python src/tools/qc_visualization_outputs.py --workers 16
```

Expected: 2,452 complete trials, zero pending trials, and 17,164 MP4s.

## Generate the manuscript workbook on a full timed run

After video QC the full runner estimates cutoff distributions and creates
`05_supplemental/Supplemental_3_QC.xlsx`. The workbook uses the timing
record from `run_release.py`. For an existing timed run, follow the
[standalone commands](README.md#generate-supplemental-3) from the repository
root. Submit the generated workbook separately with the manuscript. The
following packaging step handles only the dataset.

## 8. Package the release

```powershell
uv run python src/5_package_release.py --dry-run
uv run python src/5_package_release.py
```

Release files are written to `01_data/02_output/04_release_archives/`.

The dry run checks the QC evidence and source inventories. Stage 5 adds the
[seven RAVDESS factors and frame time](DATA_DICTIONARY.md#ravdess-factors-and-frame-time)
to each CSV as it writes the motion ZIPs. It leaves the working tables in
`01_raw_motion/` and `02_smoothed_motion/` unchanged. Use these working tables
for QC and smoothing. Use the packaged tables for the
[worked example](docs/WORKED_EXAMPLE.md).

Stage 5 verifies ZIP contents against the expected exports, including
when filenames and sizes are unchanged. If an archive is stale, first verify
that the sources and QC belong to the intended run. Then use
`uv run python src/5_package_release.py --overwrite` to rebuild all three
ZIPs and refresh the manifest and checksums. Regenerate any optional
`paper_qc.zip` after this step so its embedded checksums match.

Optional separate speech/song motion archives use the same QC evidence:

```powershell
uv run python src/tools/create_motion_channel_archives.py --dry-run
uv run python src/tools/create_motion_channel_archives.py
```

These use the same CSV layout as the unified archives and write their own
manifest and SHA-256 checksum file in the same output directory.

## Add metadata to an existing release

For an earlier FELT release with the same working CSV layouts and no
factor columns, use the following command from `02_code/`. Choose a new
output directory. The source directory must contain all three original
archives, `release_manifest.json` and `SHA256SUMS.txt`.

```sh
uv run python src/tools/repackage_release.py --source-dir ../01_data/original/04_release_archives --output-dir ../01_data/review/04_release_archives
```

The tool verifies the original archive checksums, runs the same CSV export
as Stage 5 and compares the raw and smoothed frame counts for every trial.
It copies the video ZIP unchanged and writes a new manifest and checksums.
The review directory appears only after all checks pass. Allow space for
a second set of archives. The original release and Supplemental 3 stay
in place. Fresh pipeline runs already include these columns.

## Optional custom roots

Set these before running the numbered stages and replace any explicit
default-root report paths above. The timed runner handles these paths
automatically with `--input-root` and `--output-root`.

```powershell
$env:FELT_INPUT_DIR = "D:\RAVDESS\input"
$env:FELT_OUTPUT_DIR = "D:\FELT\output"
```
