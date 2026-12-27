# Running FELT on Apple Silicon

Use a native arm64 terminal on macOS 14 or later. Start in the repository root.
The locked PyTorch, TorchVision and TorchCodec wheels come from PyPI on macOS
and the CUDA 13.0 index on Windows. Use Python 3.12 for the locked NumPy and
SciPy wheels. Python 3.11 also has wheels for these packages.

Py-Feat uses XGBoost, which requires the OpenMP runtime provided by
Homebrew's `libomp` package.

```sh
brew install uv ffmpeg@8 libomp
uv sync --project 02_code --frozen --python 3.12
uv run --project 02_code --frozen python -m pytest 02_code/tests -q -p no:cacheprovider -o pythonpath=src
```

TorchCodec 0.14 loads shared FFmpeg 4–8 libraries. FELT discovers Homebrew's
versioned installation even when the default `ffmpeg` is newer. Keep the
system default in place. To select a specific build, pass
`--ffmpeg-bin "$(brew --prefix ffmpeg@8)/bin"` or set `FFMPEG_DIR` to the
installation root. Explicit settings take priority. The runner sets the library
search path, imageio encoder and command-line tools together, including for
child processes. A standalone extractor or renderer may restart itself once
to set up the macOS library search path before importing Py-Feat.

## Check the originals with a small run

The examples use the [RAVDESS downloader](../README.md#reproduce-the-dataset)
location. For existing videos, set `input` to the parent of `01/` through
`24/` or `Actor_01/` through `Actor_24/`. Each actor must
have only one of those two folder names. The runner reads the complete MP4
inventory, ignores WAV files, and selects full audiovisual speech and song
trials. Output paths and the CSV `input` field always use `Actor_XX` names.
Use a fresh output directory outside the originals.

```sh
input="01_data/01_input"
pilot="01_data/cpu_pilot"
uv run --project 02_code --frozen python 02_code/src/run_release.py \
  --input-root "$input" --output-root "$pilot" --device cpu \
  --tracking-workers 2 --smoothing-workers 2 --render-workers 2 --video-qc-workers 4 \
  --stem 01-01-01-01-01-01-01 --stem 01-02-05-01-01-01-10 \
  --stem 01-01-08-02-02-02-18 --stem 01-02-03-02-02-02-23
uv run --project 02_code --frozen python 02_code/src/tools/package_paper_qc.py --output-root "$pilot"
(cd "$pilot/04_subset_archives" && shasum -a 256 -c SHA256SUMS.txt)
```

The first run needs network access for the Py-Feat tracking and AU mesh model
weights. Once cached in the environment, use `HF_HUB_OFFLINE=1` for offline
runs. Keep the virtual environment in place to retain those downloads.

The four trials include both channels, speech-only Actor 18, an MP4 whose
metadata overcounts by one frame, and Actor 10's known failed detection.
Expect 488 decoded frames, four raw and four smoothed CSVs, zero post-repair
gate failures, and 28 videos. Check `logs/release_timing.json`,
`qc/raw_motion_report/raw_extraction_failures.csv` and
`qc/visualization_outputs_summary.json`. The test archives and optional
`subset_qc.zip` go to `04_subset_archives/`.

Repeated `--stem` flags scope the pilot to exact filename stems. Only this
mode relaxes the smoothing calibration file inventory. It still uses the
approved cutoffs, checks coverage against the selection and verifies each
requested archive product. `--raw-qc-only` recovers an existing selection
and keeps the original pre-correction evidence.

## Choose a tracking device

- The macOS default is CPU. Each `--tracking-workers` process keeps its own
  detector and native compute pools use one thread per worker. Increase
  workers as memory allows. The standalone extractor uses `--workers`.
- To try Metal acceleration, repeat the pilot with a different output root,
  `--device mps --tracking-workers 1`. An unavailable MPS backend raises an
  error. The RetinaFace, multitask and ArcFace networks use Metal. FELT
  crops faces on the CPU so off-frame regions use the same reflection
  padding as CPU and CUDA. Py-Feat 2.0.3 otherwise repeats the edge pixels
  on Metal. Unsupported PyTorch operations can fall back to CPU unless
  `PYTORCH_ENABLE_MPS_FALLBACK=0` is set before launch.
- Windows retains `--device cuda` by default. The reference settings are
  `--batch-size 1 --pyfeat-num-workers 0`. Loader workers are per detector.
  Use `--frame-workers`, `--smoothing-workers`, `--render-workers` and
  `--video-qc-workers` to tune the other stages independently.

A valid, finite detection at the reviewed Actor 10 frame is retained and
logged as `complete_detection` by the CPU/MPS runner. The reviewed missing
row still requires the original failure pattern for repair. No other row is
automatically repaired. Compare runs using the [reproducibility
contract](../REPRODUCIBILITY.md) and keep numerical differences separate from
frame, schema, coverage and video checks.

## Run and verify the full corpus

After a successful pilot, omit all `--stem` arguments. These settings
reproduce the December 2026 reference run on MPS. Use a new output
directory. The first command previews the stages and the second runs them
while keeping the Mac awake. Keep the lid open and allow room for the ZIPs.

```zsh
input="01_data/01_input"  # Change this for an existing collection.
output="01_data/release_run"
args=(--input-root "$input" --output-root "$output" --device mps --tracking-workers 1
  --batch-size 1 --pyfeat-num-workers 0 --frame-workers 8 --smoothing-workers 12
  --render-workers 8 --video-qc-workers 16)
uv run --project 02_code --frozen python 02_code/src/run_release.py "${args[@]}" --plan
caffeinate -i uv run --project 02_code --frozen python 02_code/src/run_release.py "${args[@]}"
uv run --project 02_code --frozen python 02_code/src/tools/package_paper_qc.py --output-root "$output"
(cd "$output/04_release_archives" && shasum -a 256 -c SHA256SUMS.txt)
```

The full release requires 2,452 trials, 299,854 rows, the approved smoothing
path inventory and 17,164 decoded videos. A full run also writes
`05_supplemental/Supplemental_3_QC.xlsx` before packaging. The checksums
cover the three dataset ZIPs. The runner stops on a failed stage.
For manual recovery, set `FELT_INPUT_DIR` and `FELT_OUTPUT_DIR` to the same
absolute paths and follow [the numbered stages](../PIPELINE.md). Tracking
skips completed CSVs, smoothing reuses matching checkpoints and rendering
resumes missing products. Preserve the original pre-correction reports.

## Four-trial validation on 24 December 2026

Both CPU (two tracking workers) and MPS (one tracking worker) completed the
pilot above on arm64 with Python 3.12.13 and FFmpeg 8.1.3. Each run
matched all 488 decoded frames, repaired only the approved frame, passed
raw and smoothing QC, and verified 28 videos, three data ZIPs and a QC ZIP.
The original four clips were read from numeric directories. Windows CUDA
wheel selection was checked with a uv dry run. Execution on a Windows GPU
was outside this Mac test.

Column order, frame indices, source references, timestamps and identity
labels matched between devices. The strict elementwise comparison
(`atol=1e-6`, `rtol=1e-5`, CPU as reference) did find differences.
Counts below use that unchanged tolerance. Maxima are absolute differences
in each signal’s native units. The same identity embeddings appear in both
tables because smoothing leaves them unchanged.

| Signal | Cells per table | Raw outside | Raw max | Smoothed outside | Smoothed max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Action units | 9,760 | 208 | 2.126e-05 | 31 | 7.802e-06 |
| Blendshapes | 25,376 | 20 | 5.6e-06 | 5 | 3.92e-06 |
| Identity embeddings | 249,856 | 84,544 | 7.462e-05 | 84,544 | 7.462e-05 |
| Emotion and affect | 4,392 | 67 | 9.55e-06 | 67 | 9.55e-06 |
| Face box | 1,952 | 7 | 0.00036 | 3 | 0.0002001 |
| Face score | 488 | 0 | 0 | 0 | 0 |
| Gaze | 1,464 | 19 | 2.04e-06 | 0 | 9.327e-07 |
| Landmarks | 66,368 | 0 | 0.00033 | 0 | 0.0002601 |
| Mesh depth | 233,264 | 0 | 3.7e-07 | 0 | 1.871e-07 |
| Mesh x/y | 466,528 | 0 | 0.0004 | 0 | 0.0002601 |
| Pose | 2,928 | 0 | 4e-06 | 0 | 1.602e-06 |
