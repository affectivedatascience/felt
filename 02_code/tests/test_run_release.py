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


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_full_run_builds_supplement_from_same_release_after_video_qc(tmp_path, device):
    root = tmp_path / "full run"
    commands = release_commands(root, False, device, smoothing_workers=3)
    stages = [cmd[0] for cmd in commands]
    estimator = "tools/estimate_challis_cutoffs.py"
    workbook = "tools/generate_supplemental_qc.py"
    assert stages.count(estimator) == stages.count(workbook) == 1
    assert stages.index("2_fill_missing_values.py") < stages.index(estimator) < stages.index(workbook)
    assert stages.index("tools/qc_visualization_outputs.py") < stages.index(workbook)
    audit = commands[stages.index(estimator)]
    assert audit[audit.index("--input-root") + 1] == str(root / "01_raw_motion")
    assert audit[audit.index("--qc-root") + 1] == str(root / "qc/cutoff_estimation")
    assert audit[audit.index("--workers") + 1] == "3"
    assert {"--include-action-units", "--include-blendshapes"} <= set(audit)
    assert commands[stages.index(workbook)] == [workbook, "--output-root", str(root)]
    assert not root.exists()


def test_subset_and_post_correction_audit_do_not_generate_manuscript_material(tmp_path):
    subset = release_commands(tmp_path, False, "cpu", stems=("01-01-01-01-01-01-01",))
    audit = release_commands(tmp_path, True, "mps")
    for command in subset + audit:
        assert command[0] not in {"tools/estimate_challis_cutoffs.py", "tools/generate_supplemental_qc.py"}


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


def test_cpu_subset_passes_same_selection_to_all_gates(tmp_path: Path) -> None:
    stems = ("01-01-01-01-01-01-01", "01-02-05-01-01-01-10")
    commands = release_commands(
        tmp_path, False, "cpu", tracking_workers=3, batch_size=2, pyfeat_num_workers=1,
        frame_workers=5, smoothing_workers=6, video_qc_workers=7, stems=stems,
    )
    for command in commands:
        if command[0] in {"tools/validate_ravdess_inputs.py", "1_extract_raw_tracking.py",
                          "2_fill_missing_values.py", "5_package_release.py"}:
            assert [command[i + 1] for i, arg in enumerate(command) if arg == "--stem"] == list(stems)
        if command[0] == "1_extract_raw_tracking.py":
            assert command[1:9] == ["--device", "cpu", "--workers", "3", "--batch-size", "2",
                                    "--pyfeat-num-workers", "1"]
        if command[0] == "2_fill_missing_values.py":
            assert "--allow-complete" in command
    assert ["3_clean_signals.py", "--workers", "6", "--allow-input-manifest-mismatch"] in commands
    assert ["tools/qc_visualization_outputs.py", "--workers", "7"] in commands
    frames = next(cmd for cmd in commands if cmd[0].endswith("frame_counts.py"))
    assert frames[frames.index("--workers") + 1] == "5"


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_full_inventory_checks_are_device_independent(tmp_path, device) -> None:
    commands = release_commands(tmp_path, False, device)
    assert ["3_clean_signals.py", "--workers", "12"] in commands
    assert all("--stem" not in command for command in commands)
    assert commands[-1] == ["5_package_release.py"]
    assert commands[2] == ["1_extract_raw_tracking.py", "--device", device, "--workers", "1",
                           "--batch-size", "1", "--pyfeat-num-workers", "0"]
    if device == "cuda":
        assert ["2_fill_missing_values.py"] in commands


@pytest.mark.parametrize("flag", ["--tracking-workers", "--batch-size", "--frame-workers",
                                  "--smoothing-workers", "--video-qc-workers", "--render-workers",
                                  "--pyfeat-num-workers"])
def test_runner_rejects_bad_worker_settings(tmp_path, monkeypatch, flag):
    import run_release

    monkeypatch.setattr(run_release.sys, "argv", ["run_release", "--output-root", str(tmp_path),
                                                 "--plan", flag, "-1"])
    with pytest.raises(SystemExit) as error:
        run_release.main()
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_raw_reaudit_reuses_original_subset(tmp_path, monkeypatch, capsys):
    import run_release

    stem = "01-01-01-01-01-01-01"
    qc = tmp_path / "qc"
    qc.mkdir()
    summary = qc / "ravdess_input_summary.json"
    summary.write_text(json.dumps({"selected_stems": [stem]}), encoding="utf-8")
    args = ["run_release", "--output-root", str(tmp_path), "--raw-qc-only", "--plan"]
    monkeypatch.setattr(run_release.sys, "argv", args)
    run_release.main()
    assert f"validate_ravdess_inputs.py --stem {stem}" in capsys.readouterr().out
    monkeypatch.setattr(run_release.sys, "argv", [*args, "--stem", "01-01-01-01-01-01-02"])
    with pytest.raises(SystemExit):
        run_release.main()
    assert json.loads(summary.read_text(encoding="utf-8")) == {"selected_stems": [stem]}
