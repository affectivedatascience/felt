from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tools.qc_blendshape_histograms import empty_audit, update_audit, write_outputs
from tools.qc_raw_motion_continuous_statistics import BLENDSHAPES


def test_update_audit_counts_values_and_bounds() -> None:
    frame = pd.DataFrame({column: [0.0, 0.5, 1.0] for column in BLENDSHAPES})
    frame.loc[1, "browDownLeft"] = -0.1
    frame.loc[2, "jawOpen"] = 1.1
    audit = empty_audit()

    update_audit(audit, frame)

    assert audit["_neutral"]["n_zero"] == 1
    assert audit["_neutral"]["n_one"] == 1
    assert audit["browDownLeft"]["n_below_zero"] == 1
    assert audit["jawOpen"]["n_above_one"] == 1


def test_write_outputs_creates_split_figures_and_tables(tmp_path: Path) -> None:
    audit = empty_audit()
    frame = pd.DataFrame({column: [0.0, 0.5, 1.0] for column in BLENDSHAPES})
    update_audit(audit, frame)
    edges = np.linspace(0.0, 1.0, 6)
    counts = {
        column: np.histogram(frame[column], bins=edges)[0] for column in BLENDSHAPES
    }

    write_outputs(tmp_path, audit, counts, edges, [])

    assert (tmp_path / "blendshape_histograms_upper_face.png").stat().st_size > 0
    assert (tmp_path / "blendshape_histograms_lower_face.png").stat().st_size > 0
    histogram_rows = pd.read_csv(tmp_path / "blendshape_histogram_counts.csv")
    assert len(histogram_rows) == 52 * 5
    assert set(histogram_rows["face_group"]) == {"upper_face", "lower_face"}
