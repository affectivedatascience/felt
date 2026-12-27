"""Exercise workbook publication without requiring an external drive."""

import errno
import os
from zipfile import ZipFile

import pytest

from utils import qc_workbook as writer


def _sheet(text):
    sheet = writer.Sheet("QC", [24])
    sheet.add([text])
    return sheet


def _no_links(*_):
    raise OSError(errno.EPERM, "Hard links unavailable")


def test_drive_without_hard_links(tmp_path, monkeypatch):
    dest = tmp_path / "QC.xlsx"
    monkeypatch.setattr(os, "link", _no_links)
    writer.save_workbook([_sheet("First")], dest)
    with ZipFile(dest) as book:
        assert book.testzip() is None
        assert b"First" in book.read("xl/worksheets/sheet1.xml")
    with pytest.raises(FileExistsError):
        writer.save_workbook([_sheet("Other")], dest)
    writer.save_workbook([_sheet("Updated")], dest, overwrite=True)
    with ZipFile(dest) as book:
        assert b"Updated" in book.read("xl/worksheets/sheet1.xml")
    assert list(tmp_path.iterdir()) == [dest]


def test_existing_file_created_during_export_is_preserved(tmp_path, monkeypatch):
    dest = tmp_path / "QC.xlsx"
    package = writer._package

    def competing_export(archive, sheets):
        package(archive, sheets)
        dest.write_bytes(b"another writer")

    monkeypatch.setattr(writer, "_package", competing_export)
    monkeypatch.setattr(os, "link", _no_links)
    with pytest.raises(FileExistsError):
        writer.save_workbook([_sheet("QC")], dest)
    assert dest.read_bytes() == b"another writer"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.skipif(os.name == "nt", reason="Windows uses no-overwrite rename")
def test_no_links_fallback_cleans_up_after_failure(tmp_path, monkeypatch):
    dest = tmp_path / "QC.xlsx"

    def fail_replace(*_):
        raise OSError(errno.ENOSPC, "Disk full")

    monkeypatch.setattr(os, "link", _no_links)
    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError) as exc:
        writer.save_workbook([_sheet("QC")], dest)
    assert exc.value.errno == errno.ENOSPC
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="Windows uses no-overwrite rename")
def test_link_io_errors_propagate(tmp_path, monkeypatch):
    def fail_link(*_):
        raise OSError(errno.EIO, "Drive error")

    monkeypatch.setattr(os, "link", fail_link)
    with pytest.raises(OSError) as exc:
        writer.save_workbook([_sheet("QC")], tmp_path / "QC.xlsx")
    assert exc.value.errno == errno.EIO
    assert not list(tmp_path.iterdir())
