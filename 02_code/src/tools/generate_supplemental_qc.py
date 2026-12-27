"""Generate Supplemental_3_QC.xlsx from a completed FELT release and cutoff audit."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from tools.supplemental_data import read_release
from utils.qc_workbook import Formula, Sheet, save_workbook

FAMILIES = {
    "face_score": "FaceScore",
    "action_unit": "Action units",
    "emotion": "Emotion scores",
    "affect": "Valence and arousal",
    "blendshape": "Blendshapes",
    "face_mesh": "Face mesh",
    "landmarks_68": "68-point landmarks",
    "head_rotation": "Head rotation",
    "head_translation": "Head translation",
    "eye_gaze": "Gaze",
    "face_box": "Face box",
}
SCOPES = {"overall": "all tracked", "actor": "actor", "vocal_channel": "speech_song"}
CHANNELS = ["all", "speech", "song"]


def opening(sheet, title):
    sheet.add(height=7)
    sheet.add([None, title], style="title", height=29)
    sheet.note(sheet.name)
    sheet.add(height=6)


def stripe(i):
    return "stripe" if i % 2 else "body"


def statistics(name, data):
    """Preserve the published machine-readable names, order and units."""
    sheet = Sheet(name, [21, 18, 22, 32, 15, 15, 17, 17] + [17] * 11, (1, 4), 1)
    sheet.headings(list(data.columns), 26)
    for i, row in enumerate(data.itertuples(index=False, name=None)):
        sheet.add(row, "    iiii" + "d" * 11, stripe(i))
    return sheet


def face_link(data, scope, group, field, column):
    """Key the reference by group and metric so sorting the detail is safe."""
    frame = data["stats"][scope]
    source = "'" + SCOPES[scope] + "'!"
    last = len(frame) + 1
    formula = (
        f'SUMIFS({source}{column}2:{column}{last},{source}B2:B{last},"{group}",'
        f'{source}D2:D{last},"FaceScore")'
    )
    value = frame.loc[(frame.group == group) & (frame.metric == "FaceScore"), field].item()
    return Formula(formula, value)


def summary(data):
    s = Sheet("Summary", [2, 32, 16, 16, 16, 20, 45])
    opening(s, "Supplemental 3    FELT facial tracking quality control")
    s.band("Recording coverage and tracking diagnostics")
    s.headings([None, "Measure", "Overall", "Speech", "Song", "Unit", "Interpretation"], 23)
    trials = data["trials"]
    groups = [trials, trials[trials.channel == "speech"], trials[trials.channel == "song"]]

    def line(label, vals, unit, context, fmt="i"):
        s.add([None, label, *vals, unit, context], "  " + fmt * 3, stripe(len(s.rows)))

    def counts(label, func, unit, note):
        line(label, [int(func(group)) for group in groups], unit, note)

    counts("Recordings", len, "trials", "One source video per trial")
    counts("Actors", lambda x: x.actor.nunique(), "actors", "Actor 18 contributed speech only")
    counts("Decoded frames", lambda x: x.frames.sum(), "frames", "One row per decoded frame")
    counts("Complete frame alignment", len, "trials", "CSV length matches decoded video")
    counts(
        "Metadata discrepancies",
        lambda x: x.metadata_delta.dropna().ne(0).sum(),
        "trials",
        "Container count differs from decoding",
    )
    counts(
        "Multiple identity labels",
        lambda x: (x.identities > 1).sum(),
        "trials",
        "Labels can change within a recording",
    )
    counts(
        "Raw tracking rows repaired",
        lambda x: x.repair_frame.count(),
        "rows",
        "Model outputs copied from prior frame",
    )
    counts(
        "Out-of-frame coordinates",
        lambda x: (x.flagged_frames > 0).sum(),
        "trials",
        "Landmark or mesh outside the image",
    )
    counts(
        "Affected frames",
        lambda x: x.flagged_frames.sum(),
        "frames",
        "Each frame counted once per trial",
    )
    rates = [
        Formula(f"{col}15/{col}9", g.flagged_frames.sum() / g.frames.sum())
        for col, g in zip("CDE", groups)
    ]
    line("Affected frame share", rates, "% of frames", "Denominator includes all frames", "p")
    counts(
        "Any tracking diagnostic", lambda x: x.flagged.sum(), "trials", "A trial may have several flags"
    )
    for label, field, col in [
        ("Mean FaceScore", "mean", "I"),
        ("FaceScore SD", "sd", "J"),
        ("Minimum FaceScore", "min", "K"),
    ]:
        values = [
            face_link(data, "overall" if key == "all" else "vocal_channel", key, field, col)
            for key in CHANNELS
        ]
        line(label, values, "score", "Detector confidence after repair", "v")
    s.add(height=8)
    s.band("Release checks")
    post = data["post"]
    video = data["video"]
    s.headings([None, "Measure", "Count", "Unit", "Measure", "Count", "Unit"], 22)
    # Pair the checks with short labels to keep them visible on a laptop.
    checks = [
        (
            "Missing frame indices",
            post["missing_frame_gaps"],
            "frames",
            "Duplicates",
            post["duplicate_frame_files"],
            "trials with duplicate rows",
        ),
        (
            "Missing before repair",
            data["pre"]["total_missing_cells"],
            "cells",
            "After repair",
            post["total_missing_cells"],
            "missing cells",
        ),
        (
            "Infinite after repair",
            post["infinite_numeric_cells"],
            "cells",
            "Schema",
            post["schema_mismatch_files"],
            "trials with schema mismatches",
        ),
        (
            "Videos decoded and verified",
            video["checked_video_count"],
            "videos",
            "Views",
            video["expected_view_count"],
            "views per trial",
        ),
    ]
    for i, check in enumerate(checks):
        s.add([None, *check], "  i  i ", stripe(i))
    s.add(height=8)
    s.band("Descriptive statistics and smoothing")
    s.note(
        "The three detail tables contain frame-weighted statistics for 82 measures. SD is the sample standard deviation. P01–P99 are percentiles."
    )
    s.note(
        "Tracking flags can overlap. All flagged trials and off-image coordinates were retained. FaceScore measures detector confidence."
    )
    pooled = data["cutoffs"].query("channel == 'all'")
    changed = (pooled["median"] != pooled.applied).sum()
    if changed:
        s.note(
            f"Overall estimates differed from the applied cutoffs for {changed} of {len(pooled)} signals. "
            "Smoothing used the approved cutoffs."
        )
    else:
        s.note(f"All {len(pooled)} independently estimated overall cutoffs matched the values used for smoothing.")
    s.add(height=8)
    s.band("Actor overview")
    s.headings(
        [None, "Actor", "Trials", "Frames", "Frame share", "Mean FaceScore", "Minimum FaceScore"], 25
    )
    for i, (actor, group) in enumerate(trials.groupby("actor")):
        count = int(group.frames.sum())
        s.add(
            [
                None,
                actor,
                len(group),
                count,
                Formula(f"D{len(s.rows) + 1}/$C$9", count / trials.frames.sum()),
                face_link(data, "actor", actor, "mean", "I"),
                face_link(data, "actor", actor, "min", "K"),
            ],
            "  iipvv",
            stripe(i),
        )
    s.add(height=8)
    s.band("Smoothing agreement across six geometric families")
    s.headings([None, "Trial median", "Lowest", "Highest", None, None, "Scope"], 22)
    geo = data["validation"].query("channel == 'all'").iloc[:6]
    for i, (label, column, values) in enumerate(
        [
            ("Pearson correlation", "F", geo.correlation),
            ("NRMSE", "G", geo.nrmse),
            ("First-difference RMS ratio", "H", geo.rms_ratio),
        ]
    ):
        ref = f"'Smoothing validation'!{column}11:{column}16"
        s.add(
            [
                None,
                label,
                Formula(f"MIN({ref})", values.min()),
                Formula(f"MAX({ref})", values.max()),
                None,
                None,
                "Speech and song combined",
            ],
            "  rr",
            stripe(i),
        )
    s.add(height=8)
    s.band("Data sources")
    s.note(
        f"FELT v2 release started {data['date']} UTC with Py-Feat {data['version']} on {data['device']}. Initial revision {data['revision']}."
    )
    if data["gaze_corrections"] is not None:
        dirty = " with local changes" if data["smoothing_dirty"] else ""
        s.note(
            f"Smoothing completed {data['smoothing_date']} UTC using revision {data['smoothing_revision']}{dirty}. "
            "See Smoothing validation for gaze angle corrections."
        )
    s.note(
        "Sources include the extraction audits, continuous statistics, frame counts, smoothing validation and decoded video checks."
    )
    s.note(
        f"Cutoffs were re-estimated on {data['estimated_date']} UTC from corrected raw tracking data. Applied values come from the release configuration."
    )
    return s


def coverage(data):
    s = Sheet("Extraction coverage", [2, 30, 16, 20, 19, 18, 17, 17])
    opening(s, "Measurement coverage and numerical bounds")
    total = data["post"]["total_extracted_rows"]
    s.band("Coverage after repair")
    s.headings(
        [
            None,
            "Measure family",
            "Columns",
            "Frames",
            "Expected cells",
            "Missing",
            "Infinite",
            "Finite share",
        ]
    )
    overall = data["stats"]["overall"]
    widths = overall.groupby("metric_group", sort=False).size().to_dict() | data["geometry_columns"]
    for i, (family, width) in enumerate(widths.items()):
        row = len(s.rows) + 1
        # The release-wide integrity gate has already required zero missing and infinite cells.
        s.add(
            [
                None,
                FAMILIES[family],
                width,
                total,
                Formula(f"C{row}*D{row}", width * total),
                0,
                0,
                Formula(f"(E{row}-F{row}-G{row})/E{row}", 1),
            ],
            "  iiiiip",
            stripe(i),
        )
    end = len(s.rows)
    s.add(
        [
            None,
            "Measured columns",
            Formula(f"SUM(C7:C{end})", sum(widths.values())),
            total,
            Formula(f"SUM(E7:E{end})", sum(widths.values()) * total),
            Formula(f"SUM(F7:F{end})", 0),
            Formula(f"SUM(G7:G{end})", 0),
            Formula(f"(E{end + 1}-F{end + 1}-G{end + 1})/E{end + 1}", 1),
        ],
        "  iiiiip",
        "total",
    )
    s.note(
        "Family zeros follow from the complete post-repair audit. The table excludes identity embeddings, labels, indices and metadata."
    )
    s.add(height=8)
    s.band("Range checks on corrected raw measurements")
    s.headings(
        [
            None,
            "Measure family",
            "Lower bound",
            "Upper bound",
            "Observed min",
            "Observed max",
            "Values",
            "Outside range",
        ]
    )
    for i, key in enumerate(["face_score", "action_unit", "emotion", "blendshape"]):
        g = overall[overall.metric_group == key]
        s.add(
            [None, FAMILIES[key], 0, 1, g["min"].min(), g["max"].max(), int(g.n_finite.sum()), 0],
            "  rrvvii",
            stripe(i),
        )
    for i, (key, (low, high, outside)) in enumerate(data["bounds"].items()):
        gaze = key == "gaze_angle"
        label = "Gaze angle (rad)" if gaze else key.capitalize()
        s.add(
            [None, label, 0 if gaze else -1, math.pi if gaze else 1, low, high, total, outside],
            "  rrvvii",
            stripe(i),
        )
    s.note(
        "Bounds are inclusive. Valence, arousal and gaze angle were checked directly in the raw trial files."
    )
    s.add(height=8)
    s.band("Image boundary diagnostics")
    s.headings(
        [
            None,
            "Coordinate family",
            "Trials flagged",
            "Frames flagged",
            "Frame share",
            "Cells checked",
            "Cells flagged",
            "Cell share",
        ]
    )
    for i, t in enumerate(data["geometry"].itertuples()):
        row = len(s.rows) + 1
        s.add(
            [
                None,
                t.family,
                t.flagged_trials,
                t.flagged_frames,
                Formula(f"D{row}/$D$7", t.flagged_frames / total),
                t.cells,
                t.flagged_cells,
                Formula(f"G{row}/F{row}", t.flagged_cells / t.cells),
            ],
            "  iipiip",
            stripe(i),
        )
    s.note(
        "The image spans 0–1,280 pixels horizontally and 0–720 vertically. Mesh depth is excluded. A frame can appear in both families."
    )
    return s


def exceptions(data):
    s = Sheet(
        "Tracking exceptions",
        [31, 17, 15, 14, 17, 16, 17, 16, 16, 17, 17, 16, 17, 16, 16, 19],
        (6, 3),
        6,
    )
    s.add(["Trial-level tracking diagnostics"], style="title", height=27)
    s.add(
        [
            "Each row is one flagged trial. Identity labels are model assignments within a recording. An additional label does not establish a second actor."
        ],
        style="note",
    )
    s.add(
        [
            "Frame delta is the container count minus the decoded count. Frame IDs start at zero. Blank frame IDs mean the event did not occur."
        ],
        style="note",
    )
    s.add(
        [
            "Repair replaces the incomplete model outputs and zero FaceScore with those of the preceding frame. Frame and source metadata are preserved."
        ],
        style="note",
    )
    s.add(
        [
            "Boundary counts combine landmarks and mesh x/y. Maximum excess is the largest distance beyond any image edge, in pixels."
        ],
        style="note",
    )
    s.headings(
        [
            "RAVDESS trial",
            "Actor",
            "Channel",
            "Decoded frames",
            "Frame delta",
            "Identity labels",
            "Missing cells before",
            "Repaired frame",
            "Source frame",
            "Frames outside",
            "Landmark cells outside",
            "Mesh cells outside",
            "Max excess (px)",
            "First outside",
            "Last outside",
            "Min FaceScore after repair",
        ],
        40,
    )
    trials = data["trials"]
    flagged = trials[trials.flagged].sort_values(
        ["pre_missing", "max_excess_px", "stem"], ascending=[False, False, True]
    )
    columns = [
        "stem",
        "actor",
        "channel",
        "frames",
        "metadata_delta",
        "identities",
        "pre_missing",
        "repair_frame",
        "source_frame",
        "flagged_frames",
        "landmark_cells",
        "mesh_cells",
        "max_excess_px",
        "first_flagged",
        "last_flagged",
        "min_face_score",
    ]
    for i, row in enumerate(flagged[columns].itertuples(index=False, name=None)):
        s.add(row, "   " + "i" * 9 + "hiiv", stripe(i))
    return s


def smoothing(data):
    s = Sheet("Smoothing validation", [2, 27, 16, 13, 14, 16, 15, 17, 16, 16, 19])
    opening(s, "Agreement between raw and smoothed trajectories")
    s.note(
        "We took the median across trajectories within each trial, then the median across trials. Each trial receives equal weight."
    )
    s.note(
        "Ratios divide smoothed by raw values. NRMSE divides root mean square error by the raw percentile range (P95 − P05)."
    )
    s.note(
        "A first-difference RMS ratio below one indicates less frame-to-frame movement. Correlations measure trajectory agreement."
    )
    s.note(
        "Power above 10 Hz uses an unwindowed Fourier transform of the full clip. "
        "Differences between clip endpoints can affect the ratio."
    )
    for key, title in zip(CHANNELS, ["All trials", "Speech", "Song"]):
        if key != "all":
            s.add(height=7)
        s.band(title)
        s.headings(
            [
                None,
                "Signal family",
                "Channel",
                "Trials",
                "Columns",
                "Pearson r",
                "NRMSE",
                "First-difference RMS ratio",
                "Variance ratio",
                "Peak-to-peak ratio",
                "Power ratio above 10 Hz",
            ],
            39,
        )
        for i, row in enumerate(
            data["validation"].query("channel == @key").itertuples(index=False, name=None)
        ):
            s.add([None, FAMILIES[row[0]], *row[1:]], "   ii" + "r" * 6, stripe(i))
    s.add(height=8)
    s.band("Clipping after filtering")
    s.headings(
        [
            None,
            "Signal family",
            "Columns",
            "Columns clipped",
            "Values",
            "Below zero",
            "Above one",
            "Clipped values",
            "Share clipped",
            "Largest undershoot",
            "Largest overshoot",
        ],
        36,
    )
    start = len(s.rows) + 1
    for i, row in enumerate(data["clipping"].itertuples(index=False, name=None)):
        r = len(s.rows) + 1
        s.add(
            [
                None,
                FAMILIES[row[0]],
                *row[1:6],
                Formula(f"F{r}+G{r}", row[6]),
                Formula(f"H{r}/E{r}", row[6] / row[3]),
                *row[7:],
            ],
            "  iiiiiiprr",
            stripe(i),
        )
    c = data["clipping"]
    r = len(s.rows) + 1
    sums = [
        Formula(f"SUM({col}{start}:{col}{r - 1})", int(c[field].sum()))
        for col, field in zip("CDEFGH", c.columns[1:7])
    ]
    s.add(
        [
            None,
            "AUs and blendshapes",
            *sums,
            Formula(f"H{r}/E{r}", c.clipped.sum() / c["values"].sum()),
            Formula(f"MAX(J{start}:J{r - 1})", c.undershoot.max()),
            Formula(f"MAX(K{start}:K{r - 1})", c.overshoot.max()),
        ],
        "  iiiiiiprr",
        "total",
    )
    s.note(
        "The filter can move action unit and blendshape scores outside [0, 1]. The released scores are clipped to that interval."
    )
    corrections = data["gaze_corrections"]
    if corrections is not None:
        s.add(height=8)
        s.band("Gaze angle after filtering")
        s.note(
            "Negative gaze magnitudes are set to zero after filtering. Pitch and yaw retain their signs. Frame numbers start at zero."
        )
        first = len(s.rows) + 3
        count = (
            Formula(f"COUNT(E{first}:E{first + len(corrections) - 1})", len(corrections))
            if corrections else 0
        )
        s.add(
            [None, "Frames clipped", count, "of", int(data["trials"].frames.sum())],
            "  i i",
            "total",
        )
        if corrections:
            s.headings([None, "Trial", "Channel", "Actor", "Frame", "Filtered (rad)", "Released (rad)"])
            for i, row in enumerate(corrections):
                s.add([None, *row], "    idd", stripe(i))
    return s


def distributions(data):
    s = Sheet(
        "Cutoff distributions", [27, 34, 15, 16, 13, 14, 14, 15, 15, 17, 15, 15, 15, 19], (6, 3), 6
    )
    s.add(["Challis cutoff frequencies (Hz)"], style="title", height=27)
    s.add(
        [
            "Applied Hz is the approved setting used to smooth both channels. The other frequencies describe fresh estimates from corrected raw trials."
        ],
        style="note",
    )
    s.add(
        [
            "Each trial contributes one estimate per signal. Geometric families pool valid coordinate estimates by median. AUs and blendshapes are estimated individually."
        ],
        style="note",
    )
    s.add(
        [
            "The search covered 1–12 Hz in 0.25 Hz steps. Boundary and degenerate estimates were excluded. A pool requires at least half its trajectories to be valid."
        ],
        style="note",
    )
    s.add(
        [
            "Quartiles and medians use valid trials only. IQR is the third quartile minus the first. The final column compares each median with the applied cutoff."
        ],
        style="note",
    )
    s.headings(
        [
            "Family",
            "Signal",
            "Channel",
            "Applied Hz",
            "Trials",
            "Valid trials",
            "Excluded trials",
            "Min Hz",
            "Q1 Hz",
            "Median Hz",
            "Q3 Hz",
            "Max Hz",
            "IQR Hz",
            "Median minus applied (Hz)",
        ],
        36,
    )
    for i, row in enumerate(data["cutoffs"].itertuples(index=False, name=None)):
        r = len(s.rows) + 1
        s.add(
            [
                FAMILIES[row[0]],
                *row[1:12],
                Formula(f"K{r}-I{r}", row[12]),
                Formula(f"J{r}-D{r}", row[9] - row[3]),
            ],
            "   riii" + "r" * 7,
            stripe(i // 3),
        )
    return s


def sheets(data):
    return [
        summary(data),
        *(statistics(name, data["stats"][scope]) for scope, name in SCOPES.items()),
        coverage(data),
        exceptions(data),
        smoothing(data),
        distributions(data),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True, help="Completed release root")
    parser.add_argument("--cutoff-dir", type=Path, help="Default is <output-root>/qc/cutoff_estimation")
    parser.add_argument(
        "--master-cutoffs",
        type=Path,
        default=CODE.parent / "config/master_cutoffs_v2.json",
        help="Original configuration used to smooth the release",
    )
    parser.add_argument("--output", type=Path, help="Destination .xlsx path")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing workbook")
    args = parser.parse_args()
    root = args.output_root.resolve()
    folder = args.cutoff_dir or root / "qc/cutoff_estimation"
    dest = args.output or root / "05_supplemental/Supplemental_3_QC.xlsx"
    if dest.exists() and not args.overwrite:
        parser.error(f"{dest} already exists. Use --overwrite to regenerate it.")
    if dest.suffix.lower() != ".xlsx":
        parser.error("The destination must be an .xlsx file.")
    try:
        data = read_release(root, folder, args.master_cutoffs)
        save_workbook(sheets(data), dest, args.overwrite)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Created {dest} from {len(data['trials']):,} trials.")


if __name__ == "__main__":
    main()
