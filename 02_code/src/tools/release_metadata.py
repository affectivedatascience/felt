"""Add RAVDESS factors and elapsed seconds only to public motion CSVs."""

from __future__ import annotations

import csv
import re
from pathlib import PurePosixPath

from utils.felt_paths import (
    actor_name,
    parse_ravdess_stem,
    should_process_full_av_speech_song,
    vocal_channel_folder,
)

FACTORS = ("Modality", "Channel", "Emotion", "Intensity", "Statement", "Repetition", "Actor")
COLUMNS = (*FACTORS, "Time")
WORKING_WIDTHS = {"01_raw_motion": 2184, "02_smoothed_motion": 2183}
LEVELS = (
    ("Audiovisual", "Video-only", "Audio-only"),
    ("Speech", "Song"),
    ("Neutral", "Calm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprise"),
    ("Normal", "Strong"),
    ("S1", "S2"),
    ("R1", "R2"),
    tuple(f"A{i}" for i in range(1, 25)),
)


def factor_labels(stem: str) -> tuple[str, ...]:
    """Decode the seven fields of a RAVDESS filename, in filename order."""
    if not re.fullmatch(r"[0-9]{2}(?:-[0-9]{2}){6}", stem):
        raise ValueError(f"Invalid RAVDESS stem: {stem}")
    labels = []
    for field, levels, token in zip(FACTORS, LEVELS, stem.split("-"), strict=True):
        code = int(token)
        if not 1 <= code <= len(levels):
            raise ValueError(f"Invalid {field} code in {stem}")
        labels.append(levels[code - 1])
    return tuple(labels)


def enrich_motion_csv(member: str, original: bytes) -> tuple[bytes, int]:
    """Insert eight fields after the saved index or frame, preserving original bytes.

    Detectorv2 and Stage 3 emit one physical line per frame. Keep the original
    leading column, all measurement strings and even the line endings intact.
    """
    path = PurePosixPath(member)
    labels = factor_labels(path.stem)
    code = parse_ravdess_stem(path.stem)
    actor = actor_name(code.actor)
    expected = f"{vocal_channel_folder(code)}/{actor}/{path.stem}.csv"
    if not should_process_full_av_speech_song(code) or member not in (
        f"01_raw_motion/{expected}",
        f"02_smoothed_motion/{expected}",
    ):
        raise ValueError(f"Invalid FELT motion path: {member}")

    if (code.emotion == "01" and code.intensity == "02") or (
        code.vocal_channel == "02" and code.emotion in {"07", "08"}
    ):
        raise ValueError(f"Condition absent from the RAVDESS design: {member}")

    lines = original.splitlines(keepends=True)
    if len(lines) < 2:
        raise ValueError(f"No frame rows in {member}")
    header = next(csv.reader([lines[0].decode("utf-8-sig")]))
    if set(COLUMNS).intersection(header):
        raise ValueError(f"Metadata already present in {member}")
    first = "" if path.parts[0] == "01_raw_motion" else "frame"
    if not header or header[0] != first or header.count("frame") != 1 or header.count("input") != 1:
        raise ValueError(
            f"Expected saved index or frame first and unique frame and input in {member}"
        )
    if len(header) != WORKING_WIDTHS[path.parts[0]]:
        raise ValueError(f"Unexpected working column count in {member}: {len(header)}")
    frame_pos, input_pos = header.index("frame"), header.index("input")
    reference = f"{actor}/{path.stem}.mp4".encode()
    fields = b",".join(s.encode() for s in labels)

    def insert(line: bytes, extra: bytes) -> bytes:
        prefix, rest = line.split(b",", 1)
        return b",".join((prefix, extra, rest))

    lines[0] = insert(lines[0], ",".join(COLUMNS).encode())
    for index in range(1, len(lines)):
        line = lines[index]
        # These exports are plain numeric measurements and portable identifiers.
        # Parse quoted rows with csv.reader, keeping the original text for export.
        if b'"' in line:
            row = [s.encode() for s in next(csv.reader([line.decode()], strict=True))]
        else:
            row = line.rstrip(b"\r\n").split(b",")
        if len(row) != len(header) or row[input_pos] != reference:
            raise ValueError(f"Wrong column count or source reference in {member}, row {index}")
        frame = index - 1
        if row[frame_pos] != str(frame).encode() or row[0] != row[frame_pos]:
            raise ValueError(f"Unexpected frame or index in {member}, row {index}")
        # RAVDESS full-AV recordings use the exact NTSC rate of 30000/1001 Hz.
        seconds = f"{frame * 1001 / 30000:.9f}".encode()
        lines[index] = insert(line, fields + b"," + seconds)
    return b"".join(lines), len(lines) - 1
