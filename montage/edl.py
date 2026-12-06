"""Timeline as data: clips + music + render options, separate from execution."""
from __future__ import annotations

import json
from pathlib import Path

from .util import MontageError, guard_output


def build(clips: list[dict], target: float = 45.0, music: dict | None = None,
          render_opts: dict | None = None, meta: dict | None = None) -> dict:
    timeline = [{
        "id": f"c{i:02d}",
        "src": c["src"],
        "in": round(float(c["in"]), 3),
        "out": round(float(c["out"]), 3),
        "dur": round(float(c["out"]) - float(c["in"]), 3),
        "score": c.get("score", 0.0),
        "features": c.get("features_n", {}),
        "text": c.get("text", ""),
        "has_audio": c.get("has_audio", True),
        "source_audio": c.get("source_audio", True),
    } for i, c in enumerate(clips)]
    opts = {"width": 1920, "height": 1080, "fps": 30, "fit": "pad", "loudness_lufs": -14}
    opts.update(render_opts or {})
    return {"version": 1, "target": target, "clips": timeline,
            "music": music or None, "render": opts, "meta": meta or {}}


def duration(edl: dict) -> float:
    return round(sum(c["dur"] for c in edl.get("clips", [])), 3)


def validate(edl: dict) -> bool:
    clips = edl.get("clips") or []
    if not clips:
        raise MontageError("timeline has no clips")
    for clip in clips:
        if clip["dur"] <= 0:
            raise MontageError(f"clip {clip['id']}: non-positive duration")
        if not Path(clip["src"]).exists():
            raise MontageError(f"clip {clip['id']}: missing source {clip['src']}")
    music = edl.get("music")
    if music and not Path(music["file"]).exists():
        raise MontageError(f"missing music file: {music['file']}")
    return True


def save(edl: dict, path: str | Path) -> Path:
    path = guard_output(path, [c.get("src") for c in edl.get("clips") or []])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(edl, indent=1))
    return path


def load(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())
