"""Media discovery and ffprobe manifests."""
from __future__ import annotations

import json
from pathlib import Path

from .util import FFPROBE, file_key, log, run

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mpg", ".mpeg"}


def list_media(target: str | Path, exts=VIDEO_EXT) -> list[Path]:
    path = Path(target)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"no such file or folder: {path}")
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def probe(path: str | Path) -> dict:
    path = Path(path)
    raw = run([FFPROBE, "-v", "error", "-print_format", "json",
               "-show_format", "-show_streams", str(path)])
    data = json.loads(raw or b"{}")
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if video is None:
        raise ValueError(f"{path}: no video stream")

    num, _, den = (video.get("avg_frame_rate") or "0/1").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    rotation = 0
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = int(float(side["rotation"]))
            except (TypeError, ValueError):
                rotation = 0

    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if abs(rotation) % 180 == 90:  # displayed orientation
        width, height = height, width

    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    manifest = {
        "path": str(path),
        "key": file_key(path),
        "duration": round(duration, 3),
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "rotation": rotation,
        "has_audio": audio is not None,
        "sample_rate": int(audio.get("sample_rate") or 0) if audio else 0,
        "channels": int(audio.get("channels") or 0) if audio else 0,
        "size": path.stat().st_size,
    }
    log(f"probe {path.name}: {manifest['duration']:.1f}s {width}x{height} "
        f"audio={manifest['has_audio']}")
    return manifest
