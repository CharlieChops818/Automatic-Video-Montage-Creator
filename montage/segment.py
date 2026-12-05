"""Shot detection and candidate windowing (ffmpeg only, no OpenCV)."""
from __future__ import annotations

import math
import os
import re

from .util import FFMPEG, run

_PTS = re.compile(r"pts_time:([0-9.]+)")
_SCORE = re.compile(r"scene_score=([0-9.]+)")


def parse_scene(text: str) -> list[float]:
    """Cut timestamps from ffmpeg's ``metadata=print`` output."""
    cuts, current = [], None
    for line in text.splitlines():
        hit = _PTS.search(line)
        if hit:
            current = float(hit.group(1))
        if _SCORE.search(line) and current is not None:
            cuts.append(current)
    return sorted(set(cuts))


def scene_cuts(path: str, threshold: float = 0.25) -> list[float]:
    """Timestamps of hard cuts, using ffmpeg's scene score filter."""
    text = run([
        FFMPEG, "-hide_banner", "-nostats", "-v", "error", "-i", str(path),
        "-vf", f"select='gt(scene,{threshold})',metadata=print:file=-",
        "-an", "-f", "null", os.devnull,
    ]).decode(errors="replace")
    return parse_scene(text)


def _bounds(duration: float, cuts: list[float], min_dur: float, max_dur: float) -> list[list[float]]:
    edges = sorted({0.0, float(duration), *[c for c in cuts if 0.1 < c < duration - 0.1]})
    shots = [[a, b] for a, b in zip(edges, edges[1:]) if b - a > 0.2]

    merged: list[list[float]] = []
    for a, b in shots:
        if (merged and (b - a) < min_dur
                and (merged[-1][1] - merged[-1][0]) + (b - a) <= max_dur):
            merged[-1][1] = b
        else:
            merged.append([a, b])

    out: list[list[float]] = []
    for a, b in merged:  # split long static shots so peaks stay local
        n = max(1, math.ceil((b - a) / max_dur))
        step = (b - a) / n
        out.extend([a + i * step, a + (i + 1) * step] for i in range(n))
    return out


def windows(manifest: dict, threshold: float = 0.25,
            min_dur: float = 4.0, max_dur: float = 8.0,
            cuts: list[float] | None = None) -> list[dict]:
    """Candidate windows; ``cuts`` may be supplied by a caller that already decoded."""
    if manifest["duration"] <= 0:
        return []
    if cuts is None:
        cuts = scene_cuts(manifest["path"], threshold)
    return [{
        "src": manifest["path"],
        "key": manifest["key"],
        "start": round(a, 3),
        "end": round(b, 3),
        "dur": round(b - a, 3),
        "has_audio": manifest["has_audio"],
    } for a, b in _bounds(manifest["duration"], cuts, min_dur, max_dur)]
