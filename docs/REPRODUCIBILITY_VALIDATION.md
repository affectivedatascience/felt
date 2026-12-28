# FELT v2 reproducibility validation

## Apple Silicon reference release, December 25–26, 2026 (UTC)

The MPS build at `8c6e120` completed all 24 commands in 28,515.037 seconds.
It selected 2,452 audiovisual trials from 4,904 originals. All 299,854 rows
matched decoded source frames. The pre-correction audit recorded one failed
detection at frame 36 of Actor 10's song trial. After the reviewed repair
there were no missing or infinite cells. All 78 pooled cutoff estimates
matched the values used for smoothing. All seven views passed video QC for
each trial, covering 17,164 videos.

The follow-up smoothing run at `3e27f02` verified the raw calibration
content and processed all 2,452 files without reusing checkpoints. Comparing
the smoothed outputs byte by byte identified one changed value. The gaze
magnitude at frame 73 of `speech/Actor_13/01-01-02-02-02-01-13.csv` went
from −0.00093523 radians to zero. The AU and blendshape clipping count
remained 446,643. The raw and video archives retained their original hashes.
The corrected smoothed ZIP, release metadata, QC bundle and workbook were
regenerated separately from the initial timed run.

See the [reference commands](MACOS.md#run-and-verify-the-full-corpus) and
[processing methods](DATASET_PROCESSING_WRITEUP.md) for settings, counts
and interpretation. The earlier Windows and September runs below use
historical settings.

## RAVDESS metadata export on Apple Silicon

The [packaging step](../PIPELINE.md#add-metadata-to-an-existing-release)
added seven trial labels and elapsed seconds to the corrected reference
release. A 34-trial subset covered every actor, both channels and all eight
emotions. Packaging the working CSVs and repackaging the same trials from
the original ZIPs produced identical motion archives. Py-Feat read all 68
exported test tables and returned the same action units, emotion scores,
head poses and gaze measurements.

Across all 2,452 original audiovisual recordings, the first decoded frame
had timestamp zero. All 299,854 decoded timestamps matched
`frame * 1001 / 30000` seconds. An independent check validated the labels
against each filename and the times to nine decimal places in both motion
archives. Removing the eight added columns recovered all 4,904 original
CSVs byte for byte. The video archive retained its SHA-256 checksum.
The export required no new tracking, smoothing or video encoding.

## Windows CUDA reproduction, December 19, 2026

This earlier build ran on Windows 11 Home 26H2 (build 26300.10251) with an
AMD Ryzen 7 9700X (8 cores, 16 threads), 31.16 GiB of OS-visible RAM and
an NVIDIA GeForce RTX 5070 Ti (16,303 MiB VRAM, driver 617.42). It used
Python 3.11.15, uv 0.13.7, Py-Feat 2.0.3, PyTorch 2.13.0+cu130,
TorchCodec 0.14.0+cu130 and shared FFmpeg 8.0.1. The
[timing record](RELEASE_RUN_20261219.md) includes the interrupted render
and subsequent restart with eight workers.

On December 19, a fresh CUDA extraction from the restored MP4s wrote all
2,452 CSVs in 7,963.751 seconds with batch size one and one file-level worker.
The frame audit matched 299,854 rows to the decoded videos. Container metadata
overcounted by one frame in 832 trials. The first audit command returned a
failure for those diagnostics. The corrected command repeated the full decode
and passed with the same counts.

Before repair, 2,451 raw CSVs matched the existing corrected corpus
byte-for-byte. The only difference was `song/Actor_10/01-02-05-01-01-01-10.csv`.
Frame 36 had 2,177 blanks and a zero FaceScore. The correction audit recorded
2,177 blanks before the repair, zero afterwards, and the replacement of one
nonblank sentinel. SHA-256 comparison of corresponding CSVs after repair
matched **2,452 of 2,452 files**. The extraction revision was `c9d75c1` and
the resumed frame audit used `506f3fa`.

All 36 overall gate and diagnostic rows in the fresh raw QC summary matched
the November 2026 reference counts. See [how to regenerate the table](RAW_MOTION_QC.md#reproduce-the-reports). The failures table
contained only its header. Smoothing wrote 2,452 CSVs with zero checkpoint
reuses and zero error rows. The command took 83.670 seconds, including launch
and preflight. Its internal timer recorded 81.430 seconds for filtering and
QC aggregation. A total of 445,802 AU or blendshape values were clipped across
71 columns, matching the earlier smoothing manifest.

## September 2026 validation

The following checks were completed on 2026-09-06. Generated
smoke artifacts remain outside Git under
`01_data/reproducibility_smoke/end_to_end/`.

## Validated environment

- Windows, Python 3.11 environment resolved by `02_code/uv.lock`;
- Py-Feat 2.0.3 `Detectorv2`;
- Torch 2.13.0+cu130 and TorchCodec 0.14.0+cu130;
- NVIDIA GeForce RTX 5070 Ti; and
- FFmpeg 8.1.2 full-shared, passed explicitly with `--ffmpeg-bin`.

The machine's `FFMPEG_DIR` pointed to unsupported FFmpeg 9.0.1 during this
test. The runtime helper rejected it before Py-Feat import, and the explicit
8.1.2 path completed decoding successfully.

## Two-trial end-to-end smoke

The selected trials were:

- speech: `Actor_10/01-01-05-01-01-01-10.mp4` (117 frames); and
- song: `Actor_10/01-02-05-01-01-01-10.mp4` (139 frames).

Both were extracted from restored MP4s with CUDA, batch size one, and
Detectorv2. Decoded video QC matched every extracted frame. Pre-correction QC
reproduced the approved song exception exactly: frame 36 contained 2,177 blank
cells and a zero `FaceScore` failure sentinel.

The manifest-driven repair retained source/frame metadata and copied all model
outputs from frame 35. Post-correction QC found zero missing or infinite cells,
schema failures, unresolved/nonportable source references, frame gaps,
duplicate frames, or decoded frame-count mismatches.

Stage 3 then processed both trials with the approved configuration signature
`abc92430897d564c9fc027431d7f283cae11fa731016996dbd50dcf1bac973e0`.
Geometry, all 20 Action Units, and all 52 blendshapes were filtered. The
subset-only `--allow-input-manifest-mismatch` flag was used because a two-trial
smoke intentionally differs from the 2,452-file calibration inventory.

Stage 4 produced all seven full-length views for both trials. Independent
decoded-video QC passed all 14 MP4s, including frame counts, H.264 codec,
30 fps, and canonical dimensions. A final stage-4 dry run reported two
complete trials and zero pending.

The fresh raw and smoothed CSVs were compared with their corresponding release
files. Both schemas and shapes matched, and all numeric cells were exactly
equal: maximum absolute difference zero and zero differing cells.

## Full-corpus evidence

The existing normalized production tree separately passed the full acceptance
gates:

- restored RAVDESS input: 4,904 MP4s, with exactly 2,452 selected full-AV
  trials (1,440 speech and 1,012 song);
- corrected raw motion: 2,452 CSVs and 299,854 rows, with zero structural,
  missing/infinite-value, source-linkage, or decoded frame-count failures;
- smoothed motion: 2,452 CSVs, no smoothing failures, approved configuration
  signature; and
- canonical visualization output: 17,164 MP4s, all 17,164 independently
  decoded and accepted (2,452 in each of seven views).

Stage 5 dry-run accepted all required JSON summaries and exact inventories for
the raw, smoothed, and video products. Full archive rebuilding was deliberately
not repeated during cleanup because protected copies already exist in a
separate local backup; their hashes are recorded in
`docs/REPRODUCIBILITY_BASELINE.md`.

## Clean-checkout verification

A detached disposable worktree at commit `19a750a` was created after the
cleanup commits. Within that clean checkout, `uv sync --frozen` created a new
Python 3.12.13 environment from the lockfile and installed Py-Feat 2.0.3 and
the declared CUDA/TorchCodec stack. All 59 tests passed there.

Using only the clean checkout's scripts and explicit data roots, the input
validator accepted 4,904 MP4s, the extraction dry run selected 2,452 tasks,
the correction dry run recognized the released target as already corrected,
and the visualization dry run found 2,452 complete trials with zero pending.
Stage 5 dry-run independently accepted 2,452 raw CSVs, 2,452 smoothed CSVs,
17,164 videos, and all required QC summaries. The disposable worktree and its
generated environment were then removed; the `reproducible-v2` worktree
remained clean.
