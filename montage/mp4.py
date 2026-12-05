"""MP4/MOV header reader: a file's probe fields without spawning ffprobe.

Only the box headers are read, so a file costs a fraction of a millisecond instead of the
~16-76 ms a fresh ffprobe process costs. Anything this reader is not sure about -- a
fragmented file with no duration, a damaged box, no video track -- comes back as ``None``
and the caller falls back to ffprobe.

The fields are the ones the scan and the build use: movie duration, coded dimensions and
display rotation (as ffprobe reports them separately), whether there is audio, and the
movie's creation time.
"""
from __future__ import annotations

import math
import os
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

_EPOCH = datetime(1904, 1, 1, tzinfo=timezone.utc)
_UNIX_EPOCH_SECONDS = 2082844800  # 1970-01-01 00:00:00 as an MP4 timestamp
OFF = os.environ.get("MONTAGE_NATIVE_PROBE", "1") == "0"  # escape hatch: force ffprobe


def _boxes(fh, start: int, end: int):
    """Yield (type, payload_start, payload_end) for the boxes in ``[start, end)``."""
    pos = start
    while pos + 8 <= end:
        fh.seek(pos)
        head = fh.read(8)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head)
        header = 8
        if size == 1:  # 64-bit size follows the type
            extra = fh.read(8)
            if len(extra) < 8:
                return
            size = struct.unpack(">Q", extra)[0]
            header = 16
        elif size == 0:  # runs to the end of the parent
            size = end - pos
        if size < header or pos + size > end:
            return
        yield kind.decode("latin-1"), pos + header, pos + size
        pos += size


def _payload(fh, start: int, end: int) -> bytes:
    fh.seek(start)
    return fh.read(min(end - start, 4096))


def _timing(data: bytes):
    """(created, timescale, duration) from an mvhd payload."""
    if data[0:1] == b"\x01":
        if len(data) < 32:
            return None
        created, = struct.unpack(">Q", data[4:12])
        timescale, = struct.unpack(">I", data[20:24])
        duration, = struct.unpack(">Q", data[24:32])
    else:
        if len(data) < 20:
            return None
        created, = struct.unpack(">I", data[4:8])
        timescale, = struct.unpack(">I", data[12:16])
        duration, = struct.unpack(">I", data[16:20])
    return created, timescale, duration


def _rotation(data: bytes) -> int:
    """The display angle ffprobe reports as side data, in (-180, 180]."""
    matrix_at = 52 if data[0:1] == b"\x01" else 40
    if len(data) < matrix_at + 36:
        return 0
    a, b = (value / 65536.0 for value in struct.unpack(">2i", data[matrix_at:matrix_at + 8]))
    angle = int(round(-math.degrees(math.atan2(b, a))))
    if angle < -180:  # ffprobe keeps a half turn as -180, so do the same
        angle += 360
    elif angle > 180:
        angle -= 360
    return angle


def _dimensions(fh, start: int, end: int):
    """Coded width and height, from the stsd of one stbl."""
    for kind, child_start, child_end in _boxes(fh, start, end):
        if kind != "stsd":
            continue
        data = _payload(fh, child_start, child_end)
        if len(data) < 44:
            return None
        return struct.unpack(">HH", data[40:44])
    return None


def _handler(data: bytes) -> str:
    """The handler type ('vide', 'soun', ...) from an hdlr payload."""
    return data[8:12].decode("latin-1") if len(data) >= 12 else ""


def _track(fh, start: int, end: int) -> dict:
    """Handler type, display rotation and sample-table location of one trak."""
    found = {"kind": "", "rotation": 0, "stbl": None}
    for kind, child_start, child_end in _boxes(fh, start, end):
        if kind == "tkhd":
            found["rotation"] = _rotation(_payload(fh, child_start, child_end))
        elif kind == "mdia":
            for inner, inner_start, inner_end in _boxes(fh, child_start, child_end):
                if inner == "hdlr":
                    found["kind"] = _handler(_payload(fh, inner_start, inner_end))
                elif inner == "minf":
                    for deeper, deep_start, deep_end in _boxes(fh, inner_start, inner_end):
                        if deeper == "stbl":
                            found["stbl"] = (deep_start, deep_end)
    return found


def manifest(path: str | Path) -> dict | None:
    """The probe fields for an ISO media file, or None if ffprobe should answer."""
    if OFF:
        return None
    path = Path(path)
    try:
        with path.open("rb") as fh:
            moov = next(((start, end) for kind, start, end in _boxes(fh, 0, fh.seek(0, 2))
                         if kind == "moov"), None)
            return _from_moov(fh, *moov) if moov else None
    except (OSError, struct.error):
        return None


def _from_moov(fh, start: int, end: int) -> dict | None:
    movie = None
    tracks: list[dict] = []
    for kind, child_start, child_end in _boxes(fh, start, end):
        if kind == "mvhd":
            movie = _timing(_payload(fh, child_start, child_end))
        elif kind == "trak":
            tracks.append(_track(fh, child_start, child_end))
    if movie is None:
        return None
    created, timescale, duration = movie
    if not timescale or not duration:  # fragmented: the real duration lives elsewhere
        return None

    video = next((t for t in tracks if t["kind"] == "vide"), None)
    size = _dimensions(fh, *video["stbl"]) if video and video["stbl"] else None
    if not size or not all(size):
        return None
    width, height = size

    taken = None
    if created > _UNIX_EPOCH_SECONDS:  # 0 exports as the Unix epoch in ffmpeg
        taken = (_EPOCH + timedelta(seconds=created)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    return {
        "duration": round(duration / timescale, 3),
        "width": width,
        "height": height,
        "rotation": video["rotation"],
        "has_audio": any(t["kind"] == "soun" for t in tracks),
        "taken": taken,
    }
