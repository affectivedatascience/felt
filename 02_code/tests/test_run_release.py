import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from run_release import release_commands
from tools.package_paper_qc import package


def test_qc_reaudit_uses_a_separate_frame_report(tmp_path: Path) -> None:
    full = release_commands(tmp_path, raw_qc_only=False, device="cuda")
    qc = release_commands(tmp_path, raw_qc_only=True, device="cuda")
    assert sum(cmd[0] == "2_fill_missing_values.py" for cmd in full) == 2
    assert not any("pre_correction" in arg for cmd in qc for arg in cmd)
    assert all(cmd[0].startswith("tools/") for cmd in qc)
    assert full[-1] == ["5_package_release.py"]
    assert ["4_generate_visualizations.py", "--workers", "8"] in full
    assert ["4_generate_visualizations.py", "--dry-run", "--workers", "8"] in full
    assert ["4_generate_visualizations.py", "--workers", "3"] in release_commands(tmp_path, False, "cpu", 3)


def test_share_bundle_requires_completed_evidence_and_is_atomic(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    timing = logs / "release_timing.json"
    timing.write_text('{"stages":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="completed"):
        package(tmp_path)
    timing.write_text(json.dumps({"completed": True, "stages": []}), encoding="utf-8")
    release = tmp_path / "04_release_archives"
    release.mkdir()
    previous = release / "paper_qc.zip"
    with ZipFile(previous, "w") as bundle:
        bundle.writestr("previous", "preserve")
    with pytest.raises(FileNotFoundError):
        package(tmp_path)
    with ZipFile(previous) as bundle:
        assert bundle.read("previous") == b"preserve"
