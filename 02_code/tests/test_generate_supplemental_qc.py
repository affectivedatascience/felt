"""Exercise the supplement without a local RAVDESS release or Excel installation."""

import hashlib
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd
import pytest
from tools import generate_supplemental_qc as report
from tools.supplemental_data import (
    BOUNDED_COLUMNS,
    METRIC_GROUPS,
    STAT_COLUMNS,
    describe,
    gaze_corrections,
    scan_raw,
)
from utils.challis_smoothing import GEOMETRIC_COLUMN_GROUPS
from utils.qc_workbook import Formula, NS, Sheet, save_workbook
from utils.supplemental_smoothing import FAMILIES, METRICS


def test_raw_data_bounds_and_provenance(tmp_path):
    name = "song/Actor_01/trial.csv"
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"gaze_angle,valence,arousal\r\n0,-1,1\r\n3.15,1,-1.1\r\n")
    digest = hashlib.sha256(f"{name}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    assert scan_raw(tmp_path, {name: 2}, digest.hexdigest()) == {
        "valence": [-1, 1, 0],
        "arousal": [-1.1, 1, 1],
        "gaze_angle": [0, 3.15, 1],
    }
    for counts, error in [({}, "inventory"), ({name: 1}, "Frame count"), ({name: 2}, "different raw")]:
        with pytest.raises(ValueError, match=error):
            scan_raw(tmp_path, counts, "stale")
    path.write_bytes(b"gaze_angle,valence,arousal\n0,NaN,0\n")
    with pytest.raises(ValueError, match="non-finite valence"):
        scan_raw(tmp_path, {name: 1}, "stale")


def test_gaze_audit_matches_inventory_and_manifest(tmp_path):
    counts = {"song/Actor_01/trial.csv": 2}
    manifest = {"gaze_angle_clipped_count": 1}
    path = tmp_path / "gaze_angle_corrections.csv"
    header = "relative_path,frame,preclip_rad,postclip_rad\n"
    record = "song/Actor_01/trial.csv,0,-0.003,0\n"
    assert gaze_corrections(tmp_path, counts, {}) is None
    with pytest.raises(FileNotFoundError):
        gaze_corrections(tmp_path, counts, manifest)
    path.write_text(header)
    assert gaze_corrections(tmp_path, counts, {"gaze_angle_clipped_count": 0}) == []
    for invalid in ("", record * 2, record.replace(",0,", ",2,"), record.replace("-", ""),
                    record.replace("trial", "missing"), record.replace(",0\n", ",1\n")):
        path.write_text(header + invalid)
        with pytest.raises(ValueError, match="gaze correction|Gaze correction"):
            gaze_corrections(tmp_path, counts, manifest)
    path.write_text(header + record)
    assert gaze_corrections(tmp_path, counts, manifest) == [
        ("trial", "song", "Actor_01", 0, -0.003, 0.0)
    ]


@pytest.fixture
def descriptive_files(tmp_path):
    folder = tmp_path / "raw_motion_report"
    folder.mkdir()
    trials = pd.DataFrame(
        {"actor": ["Actor_01", "Actor_01"], "channel": ["speech", "song"], "frames": [4, 6]}
    )
    rows = [
        [scope, group, family, metric, n, n, 0, 0, 0.8, 0.0, *([0.8] * 9)]
        for scope, group, n in [
            ("overall", "all", 10),
            ("actor", "Actor_01", 10),
            ("vocal_channel", "speech", 4),
            ("vocal_channel", "song", 6),
        ]
        for metric, family in METRIC_GROUPS.items()
    ]
    pd.DataFrame(rows, columns=["scope", "group", "metric_group", "metric", *STAT_COLUMNS]).to_csv(
        folder / "continuous_value_statistics.csv", index=False
    )
    pd.DataFrame(
        {
            "scope": "overall",
            "group": "all",
            "metric": sorted(BOUNDED_COLUMNS),
            "expected_min": 0,
            "expected_max": 1,
            "out_of_range_count": 0,
        }
    ).to_csv(folder / "continuous_value_range_checks.csv", index=False)
    return trials


def test_duplicate_metric_rejected(tmp_path, descriptive_files):
    path = tmp_path / "raw_motion_report/continuous_value_statistics.csv"
    df = pd.read_csv(path)
    df.iloc[1] = df.iloc[0]
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        describe(tmp_path, descriptive_files)


def number_format(xml, sheet, address):
    cell = xml[f"xl/worksheets/sheet{sheet}.xml"].find(f".//{{*}}c[@r='{address}']")
    styles = xml["xl/styles.xml"]
    index = styles.find("{*}cellXfs")[int(cell.get("s"))].get("numFmtId")
    return styles.find(f"{{*}}numFmts/{{*}}numFmt[@numFmtId='{index}']").get("formatCode")


def test_small_measurements_stay_numeric_and_visible(tmp_path):
    sheet = Sheet("Scores", [17] * 5)
    sheet.add([1.55e-10, -1.27e-10, 0, 0.001, Formula("A1", 1.55e-10)], "dvdvd")
    path = tmp_path / "tiny.xlsx"
    save_workbook([sheet], path)
    with ZipFile(path) as z:
        xml = {name: ET.fromstring(z.read(name)) for name in z.namelist()}
    for address, expected in [("A1", 1.55e-10), ("B1", -1.27e-10), ("E1", 1.55e-10)]:
        cell = xml["xl/worksheets/sheet1.xml"].find(f".//{{*}}c[@r='{address}']")
        assert float(cell.findtext("{*}v")) == expected
        assert "E+" in number_format(xml, 1, address)
    assert number_format(xml, 1, "C1") == "0.00000000"
    assert number_format(xml, 1, "D1") == "0.000000"


def test_workbook_from_reports(monkeypatch, tmp_path, descriptive_files):
    stats = describe(tmp_path, descriptive_files)
    trials = descriptive_files.assign(
        stem=["a", "b"],
        metadata_delta=0,
        identities=1,
        pre_missing=0,
        repair_frame=None,
        source_frame=None,
        flagged_frames=[1, 0],
        landmark_cells=[1, 0],
        mesh_cells=0,
        max_excess_px=[0.5, 0],
        first_flagged=0,
        last_flagged=0,
        min_face_score=0.8,
        flagged=[True, False],
    )
    evidence = {
        "date": "2026-12-01",
        "estimated_date": "2026-12-02",
        "version": "test",
        "revision": "test",
        "smoothing_date": "2026-12-03",
        "smoothing_revision": "updated",
        "smoothing_dirty": False,
        "gaze_corrections": [("a", "speech", "Actor_01", 0, -0.002, 0.0)],
        "device": "CPU",
        "trials": trials,
        "stats": stats,
        "pre": {"total_missing_cells": 0},
        "post": {
            "missing_frame_gaps": 0,
            "duplicate_frame_files": 0,
            "total_missing_cells": 0,
            "infinite_numeric_cells": 0,
            "schema_mismatch_files": 0,
            "total_extracted_rows": 10,
        },
        "video": {"checked_video_count": 14, "expected_view_count": 7},
        "geometry_columns": {k: len(v) for k, v in GEOMETRIC_COLUMN_GROUPS.items()},
        "geometry": pd.DataFrame(
            [
                {
                    "family": "Face mesh x/y",
                    "flagged_trials": 0,
                    "flagged_frames": 0,
                    "cells": 9560,
                    "flagged_cells": 0,
                }
            ]
        ),
        "bounds": {"valence": (-1, 1, 0), "arousal": (-1, 1, 0), "gaze_angle": (0, 1, 0)},
        "validation": pd.DataFrame(
            [[k, c, 2, len(v), *([0.9] * 6)] for c in report.CHANNELS for k, v in FAMILIES.items()],
            columns=["family", "channel", "trials", "columns", *METRICS.values()],
        ),
        "clipping": pd.DataFrame(
            [["action_unit", 20, 1, 200, 1, 2, 3, 0.05, 0.1]],
            columns=[
                "family",
                "columns",
                "affected_columns",
                "values",
                "below",
                "above",
                "clipped",
                "undershoot",
                "overshoot",
            ],
        ),
        "cutoffs": pd.DataFrame(
            [["face_mesh", "face_mesh", "all", 3.75, 2, 2, 0, 2, 3, 5, 6, 7, 3]],
            columns=[
                "family",
                "pool_key",
                "channel",
                "applied",
                "videos",
                "valid",
                "invalid",
                "minimum",
                "q1",
                "median",
                "q3",
                "maximum",
                "iqr",
            ],
        ),
    }
    monkeypatch.setattr(report, "read_release", lambda *_: evidence)
    monkeypatch.setattr(sys, "argv", ["generate_supplemental_qc.py", "--output-root", str(tmp_path)])
    report.main()
    dest = tmp_path / "05_supplemental/Supplemental_3_QC.xlsx"
    with ZipFile(dest) as z:
        assert z.testzip() is None
        xml = {name: ET.fromstring(z.read(name)) for name in z.namelist()}
        assert "xl/styles.xml" in xml
        for rel in xml["xl/_rels/workbook.xml.rels"]:
            assert "xl/" + rel.get("Target") in xml
        assert [s.get("name") for s in xml["xl/workbook.xml"].iter(f"{{{NS}}}sheet")] == [
            "Summary",
            "all tracked",
            "actor",
            "speech_song",
            "Extraction coverage",
            "Tracking exceptions",
            "Smoothing validation",
            "Cutoff distributions",
        ]

        def cell(sheet, address, tag="v"):
            return xml[f"xl/worksheets/sheet{sheet}.xml"].findtext(
                f".//{{*}}c[@r='{address}']/{{*}}{tag}"
            )

        assert cell(1, "C16", "f") == "C15/C9"
        assert float(cell(1, "C16")) == 0.1
        assert "SUMIFS" in cell(1, "F36", "f")
        assert float(cell(1, "C40")) == 0.9  # One actor in this fixture
        assert cell(5, "C18") == "1665"
        assert cell(6, "N7") == "0"
        assert cell(7, "C50", "f") == "COUNT(E52:E52)"
        assert cell(7, "C50") == "1"
        assert cell(7, "E50") == "10"
        assert cell(7, "E52") == "0"
        assert float(cell(7, "F52")) == -0.002
        assert float(cell(7, "G52")) == 0.0
        assert cell(8, "N7", "f") == "J7-D7"
        assert float(cell(8, "N7")) == 1.25
        for col in "DHIJKLMN":
            assert number_format(xml, 8, col + "7") == "0.0000"
        assert "1 of 1" in cell(1, "B32", "is/{*}t")
        assert "endpoints" in cell(7, "B8", "is/{*}t")
        evidence["cutoffs"]["median"] = evidence["cutoffs"]["applied"]
        assert "matched" in report.summary(evidence).rows[31][0][1]
        for i in [2, 3, 4, 6, 8]:
            sheet = xml[f"xl/worksheets/sheet{i}.xml"]
            assert sheet.find(".//{*}pane").get("state") == "frozen"
            assert sheet.find("{*}autoFilter") is not None
    with pytest.raises(SystemExit) as exc:
        report.main()
    assert exc.value.code == 2


def test_safe_text_and_failed_overwrite(tmp_path):
    path = tmp_path / "report.xlsx"
    sheet = Sheet("Values & labels", [15])
    sheet.add(["=1+1 & <2"])
    save_workbook([sheet], path)
    with ZipFile(path) as z:
        xml = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        assert xml.findtext(".//{*}t") == "=1+1 & <2"
        assert xml.find(".//{*}f") is None
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_workbook([sheet], path)
    sheet.add([float("nan")])
    with pytest.raises(ValueError, match="Non-finite"):
        save_workbook([sheet], path, overwrite=True)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
