"""MP4/MOV header reader: a file's probe fields without spawning ffprobe.

Only the box tables are read, so a file costs a couple of milliseconds instead of the
~16-76 ms a fresh ffprobe process costs. Anything this reader is not sure about -- a
fragmented file with no sample table, an edit list shape it does not model, a damaged
box, no video track -- comes back as ``None`` and the caller falls back to ffprobe.

The fields are the ones the scan and the build use: duration, coded dimensions and
display rotation (as ffprobe reports them separately), whether there is audio, and the
movie's creation time.

Duration is counted the way ffmpeg counts it rather than read from ``mvhd``: each track
presents its sample table from its start time (an empty first edit delays the media, a
plain edit cuts it short, a reorder delay starts it late), and the file is as long as the
furthest track end. That agrees with ffprobe to the millisecond.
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
    return fh.read(min(end - start, 8192))


def _timing(data: bytes):
    """(created, timescale, duration) from an mvhd/mdhd payload."""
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


def _rescale(value: int, num: int, den: int) -> int:
    """``value * num / den`` rounded to nearest, the way av_rescale() rounds."""
    if not den:
        return 0
    total = value * num
    half = den // 2
    return (total + half) // den if total >= 0 else -((-total + half) // den)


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


def _dimensions(data: bytes):
    """Coded width and height from a video stsd payload."""
    if len(data) < 44:
        return None
    return struct.unpack(">HH", data[40:44])


def _handler(data: bytes) -> str:
    """The handler type ('vide', 'soun', ...) from an hdlr payload."""
    return data[8:12].decode("latin-1") if len(data) >= 12 else ""


def _ticks(fh, start: int, end: int):
    """Total sample duration, in track ticks, from a time-to-sample payload range."""
    fh.seek(start)
    head = fh.read(8)
    if len(head) < 8:
        return None
    entries, = struct.unpack(">I", head[4:8])
    if not entries or end - start < 8 + entries * 8:
        return None
    body = fh.read(entries * 8)
    if len(body) < entries * 8:
        return None
    return sum(count * delta for count, delta in struct.iter_unpack(">II", body))


def _reorder_delay(data: bytes) -> int:
    """First composition offset of a ctts payload: how late the media starts."""
    if len(data) < 16 or not struct.unpack(">I", data[4:8])[0]:
        return 0
    return struct.unpack(">i" if data[0] == 1 else ">I", data[12:16])[0]


def _edits(fh, start: int, end: int) -> list[tuple[int, int]]:
    """(segment length in movie ticks, media time) from an edts payload."""
    for kind, child_start, child_end in _boxes(fh, start, end):
        if kind != "elst":
            continue
        data = _payload(fh, child_start, child_end)
        if len(data) < 8:
            return []
        wide = data[0] == 1
        entries, = struct.unpack(">I", data[4:8])
        step = 20 if wide else 12
        if len(data) < 8 + entries * step:
            return []
        return [struct.unpack(">Qq" if wide else ">Ii", data[8 + i * step:8 + i * step + step - 4])
                for i in range(entries)]
    return []


def _track(fh, start: int, end: int) -> dict:
    """What this reader needs from one trak: handler, rotation, timing and tables."""
    found = {"kind": "", "rotation": 0, "timescale": 0, "edits": [],
             "size": None, "ticks": None, "delay": 0}
    for kind, child_start, child_end in _boxes(fh, start, end):
        if kind == "tkhd":
            found["rotation"] = _rotation(_payload(fh, child_start, child_end))
        elif kind == "edts":
            found["edits"] = _edits(fh, child_start, child_end)
        elif kind == "mdia":
            for inner, inner_start, inner_end in _boxes(fh, child_start, child_end):
                if inner == "hdlr":
                    found["kind"] = _handler(_payload(fh, inner_start, inner_end))
                elif inner == "mdhd":
                    timing = _timing(_payload(fh, inner_start, inner_end))
                    found["timescale"] = timing[1] if timing else 0
                elif inner == "minf":
                    for deeper, deep_start, deep_end in _boxes(fh, inner_start, inner_end):
                        if deeper == "stbl":
                            _read_tables(fh, deep_start, deep_end, found)
    return found


def _read_tables(fh, start: int, end: int, found: dict) -> None:
    """Fill in the sample entry and timing tables of one stbl."""
    for kind, child_start, child_end in _boxes(fh, start, end):
        if kind == "stsd":
            found["size"] = _dimensions(_payload(fh, child_start, child_end))
        elif kind == "stts" and found["ticks"] is None:
            found["ticks"] = _ticks(fh, child_start, child_end)
        elif kind == "ctts" and not found["delay"]:
            found["delay"] = _reorder_delay(_payload(fh, child_start, child_end))


def _presented(track: dict, movie_timescale: int):
    """(start, length) in seconds of the media this track presents, as ffmpeg counts it."""
    ticks, timescale = track["ticks"], track["timescale"]
    if not ticks or not timescale:
        return None

    edits = list(track["edits"])
    start = 0
    if edits and edits[0][1] == -1:  # empty edit: the media is delayed, not trimmed
        start = _rescale(edits.pop(0)[0], timescale, movie_timescale)
        if len(edits) > 1:
            return None
    else:
        if len(edits) > 1:  # several cuts: an edit list shape this reader does not model
            return None
        if edits:
            segment = _rescale(edits[0][0], timescale, movie_timescale)
            if segment <= 0:
                return None
            ticks = min(ticks, segment)
        else:
            start = track["delay"]  # B-frame reorder delay
    return start / timescale, ticks / timescale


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
    created, movie_timescale, _ = movie
    if not movie_timescale:
        return None

    video = next((t for t in tracks if t["kind"] == "vide"), None)
    if video is None or not video["size"] or not all(video["size"]):
        return None

    spans = []
    for track in tracks:
        if track["kind"] not in ("vide", "soun"):
            continue
        span = _presented(track, movie_timescale)
        if span is None:  # a track this reader cannot count
            return None
        spans.append(span)
    if not spans:
        return None
    duration = (max(started + length for started, length in spans)
                - min(started for started, _ in spans))

    taken = None
    if created > _UNIX_EPOCH_SECONDS:  # 0 exports as the Unix epoch in ffmpeg
        taken = (_EPOCH + timedelta(seconds=created)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    return {
        "duration": round(duration, 3),
        "width": video["size"][0],
        "height": video["size"][1],
        "rotation": video["rotation"],
        "has_audio": any(t["kind"] == "soun" for t in tracks),
        "taken": taken,
    }
