"""Small, deterministic Office Open XML writer for the FELT supplement.

The release CLI only needs the existing uv environment. Records are typed
values, never executable spreadsheet input. Only Formula objects emit formulas.
"""

from __future__ import annotations

import errno
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


@dataclass(frozen=True)
class Formula:
    expression: str
    value: float


@dataclass
class Sheet:
    name: str
    widths: list[int]
    freeze: tuple[int, int] = (0, 0)  # rows, columns
    header: int = 0  # first row of the filterable range
    rows: list = field(default_factory=list)

    def add(self, values=(), formats="", style="body", height=17):
        if len(values) > len(self.widths) or len(formats) > len(values):
            raise ValueError(f"Invalid row on {self.name}")
        self.rows.append((list(values), formats.ljust(len(values)), style, height))

    def band(self, label: str) -> None:
        self.add(["x", label], style="band", height=21)

    def note(self, text: str) -> None:
        self.add([None, text], style="note", height=19)

    def headings(self, labels: list, height=32) -> None:
        self.add(labels, style="header", height=height)


# The largest table has 19 columns. Styles are shared across all eight sheets.
COLUMNS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUMBERS = {
    " ": "General",
    "i": "#,##0",
    "p": "0.00%",
    "v": "0.000000",
    "h": "0.000",
    "r": "0.0000",
    "a": "0.0000%",
    "d": "0.00000000",
    "e": "0.00000E+00",
}
PALETTE = {  # font colour, background, points, bold
    "body": ("193447", "FFFFFF", 10, False),
    "stripe": ("193447", "F1F6F8", 10, False),
    "title": ("11384C", "FFFFFF", 15, True),
    "band": ("FFFFFF", "134A5D", 11, True),
    "header": ("153C50", "D7ECEF", 10, True),
    "note": ("425E70", "FFFFFF", 10, False),
    "total": ("0C534F", "E2F3ED", 10, True),
    "marker": ("BCD1DA", "FFFFFF", 10, False),
}
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'


def _styles() -> str:
    formats = "".join(
        f'<numFmt numFmtId="{n}" formatCode={quoteattr(code)}/>'
        for n, code in enumerate(list(NUMBERS.values())[1:], 164)
    )
    fonts, fills, styles = [], [], []
    for i, (role, (ink, fill, size, bold)) in enumerate(PALETTE.items()):
        fonts.append(
            f'<font>{"<b/>" if bold else ""}<sz val="{size}"/>'
            f'<color rgb="FF{ink}"/><name val="Calibri"/></font>'
        )
        fills.append(
            f'<fill><patternFill patternType="solid"><fgColor rgb="FF{fill}"/>'
            '<bgColor indexed="64"/></patternFill></fill>'
        )
        for j in range(len(NUMBERS)):
            align = (
                'horizontal="center" wrapText="1"'
                if role == "header"
                else ('horizontal="right"' if j else 'horizontal="left"')
            )
            border = int(role == "title")
            styles.append(
                f'<xf numFmtId="{163 + j if j else 0}" fontId="{i}" fillId="{i + 2}" '
                f'borderId="{border}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" '
                f'applyNumberFormat="1" applyAlignment="1"><alignment {align} vertical="center"/></xf>'
            )
    return (
        XML + f'<styleSheet xmlns="{NS}"><numFmts count="{len(NUMBERS) - 1}">{formats}</numFmts>'
        f'<fonts count="{len(fonts)}">{"".join(fonts)}</fonts>'
        f'<fills count="{len(fills) + 2}"><fill><patternFill patternType="none"/></fill>'
        f'<fill><patternFill patternType="gray125"/></fill>{"".join(fills)}</fills>'
        '<borders count="2"><border/><border><bottom style="thin">'
        '<color rgb="FFA0C4CC"/></bottom></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        f'<cellXfs count="{len(styles)}">{"".join(styles)}</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )


def _cell(address, value, fmt, role):
    # Keep tiny measurements distinguishable from true zeros without changing the value.
    number = value.value if isinstance(value, Formula) else value
    if fmt in ("v", "d") and isinstance(number, (float, int)) and 0 < abs(number) < 1e-6:
        fmt = "e"
    style = list(PALETTE).index(role) * len(NUMBERS) + list(NUMBERS).index(fmt)
    cell = f'<c r="{address}" s="{style}"'
    if value is None:
        return cell + "/>"
    if isinstance(value, str):
        return cell + f' t="inlineStr"><is><t>{escape(value)}</t></is></c>'
    formula = ""
    if isinstance(value, Formula):
        formula = f"<f>{escape(value.expression)}</f>"
        value = value.value
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value at {address}")
    return cell + f">{formula}<v>{value}</v></c>"


def _worksheet(sheet: Sheet) -> str:
    bottom = f"{COLUMNS[len(sheet.widths) - 1]}{len(sheet.rows)}"
    rows, cols = sheet.freeze
    pane = ""
    if rows or cols:
        active = "bottomRight" if rows and cols else ("bottomLeft" if rows else "topRight")
        pane = (
            f'<pane xSplit="{cols}" ySplit="{rows}" topLeftCell="{COLUMNS[cols]}{rows + 1}" '
            f'activePane="{active}" state="frozen"/>'
        )
    chunks = [
        XML,
        f'<worksheet xmlns="{NS}"><sheetPr><pageSetUpPr fitToPage="1"/></sheetPr><dimension ref="A1:{bottom}"/>',
        (
            f'<sheetViews><sheetView workbookViewId="0" showGridLines="0">{pane}'
            "</sheetView></sheetViews><cols>"
        ),
    ]
    for n, width in enumerate(sheet.widths, 1):
        chunks.append(f'<col min="{n}" max="{n}" width="{width}" customWidth="1"/>')
    chunks.append("</cols><sheetData>")
    for n, (values, formats, role, height) in enumerate(sheet.rows, 1):
        chunks.append(f'<row r="{n}" ht="{height}" customHeight="1">')
        if role in ("band", "title"):
            values = values + [None] * (len(sheet.widths) - len(values))
        for i, (v, fmt) in enumerate(zip(values, formats.ljust(len(values)))):
            style = "marker" if i == 0 and role == "band" else role
            chunks.append(_cell(f"{COLUMNS[i]}{n}", v, fmt, style))
        chunks.append("</row>")
    chunks.append("</sheetData>")
    if sheet.header and len(sheet.rows) > sheet.header:
        chunks.append(f'<autoFilter ref="A{sheet.header}:{bottom}"/>')
    chunks.append('<pageSetup orientation="landscape" fitToWidth="1" fitToHeight="0"/></worksheet>')
    return "".join(chunks)


def _package(archive: ZipFile, sheets: list[Sheet]) -> None:
    def put(path, xml):
        archive.writestr(ZipInfo(path), xml.encode("utf-8"), compress_type=ZIP_DEFLATED)

    def rel(idx, kind, target):
        return f'<Relationship Id="rId{idx}" Type="{REL}/{kind}" Target="{target}"/>'

    rels = XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    put("_rels/.rels", rels + rel(1, "officeDocument", "xl/workbook.xml") + "</Relationships>")
    put("xl/styles.xml", _styles())
    entries = []
    parts = {"workbook.xml": "sheet.main", "styles.xml": "styles"}
    for i, sheet in enumerate(sheets, 1):
        part = f"worksheets/sheet{i}.xml"
        put("xl/" + part, _worksheet(sheet))
        parts[part] = "worksheet"
        rels += rel(i, "worksheet", part)
        entries.append(f'<sheet name={quoteattr(sheet.name)} sheetId="{i}" r:id="rId{i}"/>')
    rels += rel(len(sheets) + 1, "styles", "styles.xml")
    put("xl/_rels/workbook.xml.rels", rels + "</Relationships>")
    put(
        "xl/workbook.xml",
        XML + f'<workbook xmlns="{NS}" xmlns:r="{REL}">'
        '<bookViews><workbookView activeTab="0"/></bookViews>'
        f'<sheets>{"".join(entries)}</sheets><calcPr fullCalcOnLoad="1"/></workbook>',
    )
    overrides = "".join(
        f'<Override PartName="/xl/{path}" ContentType="application/vnd.openxmlformats-officedocument.'
        f'spreadsheetml.{kind}+xml"/>'
        for path, kind in parts.items()
    )
    put(
        "[Content_Types].xml",
        XML + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        f'<Default Extension="xml" ContentType="application/xml"/>{overrides}</Types>',
    )


def _publish_new(temp: Path, path: Path) -> None:
    """Publish a finished workbook without replacing a concurrent export."""
    if os.name == "nt":
        # Windows rename fails if the destination already exists.
        os.rename(temp, path)
        return
    try:
        os.link(temp, path)
        return
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}:
            raise

    # Some external volumes (e.g. exFAT) cannot create hard links. Reserve
    # the destination exclusively, then replace it with the complete ZIP.
    with path.open("xb") as reservation:
        try:
            os.replace(temp, path)
        except BaseException:
            if path.exists() and os.path.samefile(path, reservation.fileno()):
                path.unlink()
            raise


def save_workbook(sheets: list[Sheet], path: Path, overwrite: bool = False) -> None:
    """Publish only a complete workbook, next to the destination on the same volume."""
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Expected an .xlsx output path")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with ZipFile(temp, "w") as archive:
            _package(archive, sheets)
        if overwrite:
            os.replace(temp, path)
        else:
            _publish_new(temp, path)
    finally:
        temp.unlink(missing_ok=True)
