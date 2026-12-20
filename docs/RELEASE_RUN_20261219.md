# FELT v2 full-corpus reproduction

Active processing took **36,608.545 seconds**, including 113.344 seconds for the first frame audit. The stopped two-worker render took 5,090.946 seconds. Total paused time was 41,389.600 seconds.

Extraction used the original revision. From the repeated decoded-frame audit onward the run used `506f3fadf34a841110b2399228cc40f2c27e7ca3`. The visualization stage restarted from an empty video directory with eight workers at revision `8f90b83de18ea1916137148714acac80bea20207`. The first audit returned an error for container metadata differences despite complete decoded-row agreement.

The full run took **77,998.146 seconds** from source validation through archive verification. It started at 2026-12-19T14:55:12.487068+00:00 and ended at 2026-12-20T12:35:10.632947+00:00.

Processing revision `c9d75c1823c700ab9ed633d2412a8943a66baa6c`. Source acquisition and dependency installation preceded the timer.

| Command | Wall seconds |
| --- | ---: |
| Validate RAVDESS inputs | 0.415 |
| Extract raw tracking (dry run) | 0.299 |
| Extract raw tracking | 7,963.751 |
| Decode source videos and compare row counts | 126.236 |
| Audit extraction integrity (pre-correction) | 71.693 |
| Audit missing values | 69.059 |
| Apply reviewed correction (dry run) | 0.141 |
| Apply reviewed correction | 0.108 |
| Audit extraction integrity (post-correction) | 69.385 |
| Compute continuous-value statistics | 148.088 |
| Check out-of-frame coordinates | 146.476 |
| Summarize raw QC | 0.575 |
| Plot continuous-value overview | 1.339 |
| Plot raw QC overview | 0.919 |
| Generate AU histograms | 30.529 |
| Generate blendshape histograms | 40.047 |
| Smooth motion and validate signals | 83.670 |
| Render seven views per trial (dry run) | 1.225 |
| Render seven views per trial | 20,879.239 |
| Independently decode visualization videos | 588.607 |
| Build and verify release archives (dry run) | 2.653 |
| Build and verify release archives | 1,178.209 |

All 2,452 raw CSVs matched the decoded input lengths, with 299,854 rows and 0 missing cells after correction. The independent video audit accepted all 17,164 MP4s.
Compared with the historical raw corpus, **2,452 of 2,452 trials matched exactly**. Comparison method: SHA-256 of complete CSV bytes.
Compared with the historical smooth corpus, **2,452 of 2,452 trials matched exactly**. Comparison method: All decoded CSV field strings and row counts after moving frame first and omitting the matching saved index.
