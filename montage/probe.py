"""Media discovery and ffprobe manifests."""
from __future__ import annotations

import json
from pathlib import Path

from . import mp4
from .util import FFPROBE, bar_live, file_key, json_dir, key, load, log, run, save

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mpg", ".mpeg"}
CACHE_VERSION = 2  # bumped whenever a manifest field changes meaning


def list_media(target: str | Path, exts=VIDEO_EXT) -> list[Path]:
    path = Path(target)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"no such file or folder: {path}")
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _stamp(path: Path):
    """What makes a cached manifest stale: a different size or modification time."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, round(stat.st_mtime, 3)


def _cached(cache, path: Path) -> dict | None:
    """The saved manifest for this file, if it was written by this version.

    The JSON moved into ``cache/json/probes``; a cache written before that is still read
    from ``cache/probes``, so reorganising the folder never costs a full re-probe.
    """
    name = key(str(path.resolve()))
    folder = json_dir(cache)
    for where in (folder / "probes", folder.parent / "probes"):
        saved = load(where, name)
        if isinstance(saved, dict) and saved.get("version") == CACHE_VERSION:
            return saved
    return None


def saved(path: str | Path, cache=None) -> dict | None:
    """The manifest already on disk for this file, if the file has not changed since.

    No ffprobe and no log line: the GUI asks this for every candidate file before a build,
    and only files whose saved entry still matches their size and modification time count.
    """
    path = Path(path)
    entry = _cached(cache, path)
    if entry and (entry.get("size"), entry.get("mtime")) == _stamp(path):
        return dict(entry["manifest"], path=str(path))
    return None


def _remember(cache, path: Path, stamp, manifest: dict) -> None:
    if not stamp:
        return
    try:
        save(json_dir(cache) / "probes", key(str(path.resolve())),
             {"version": CACHE_VERSION, "size": stamp[0], "mtime": stamp[1],
              "manifest": manifest})
    except OSError as exc:  # a read-only project folder must not kill a build
        log(f"probe cache: could not write ({exc})")


def probe(path: str | Path, cache: str | Path | None = None) -> dict:
    """The manifest for one file, kept on disk so later montages skip ffprobe."""
    path = Path(path)
    stamp = _stamp(path)
    saved = _cached(cache, path)
    cached = bool(saved and (saved.get("size"), saved.get("mtime")) == stamp)
    manifest = dict(saved["manifest"], path=str(path)) if cached else _manifest(path, stamp)
    # a file's own line is detail: the sink and a log file keep it, a live bar does not
    log(f"probe {path.name}: {manifest['duration']:.1f}s audio={manifest['has_audio']}"
        f"{' [cached]' if cached else ''}", echo=not bar_live())
    if not cached:
        _remember(cache, path, stamp, manifest)
    return manifest


def _manifest(path: Path, stamp) -> dict:
    """The header read in process when it can answer, ffprobe when it cannot.

    Only what the pipeline reads: the edit and the cache need a duration, the audio
    presence and a content key, nothing else.
    """
    size = stamp[0] if stamp else path.stat().st_size
    native = mp4.manifest(path)
    if native is not None:
        return {"path": str(path), "key": file_key(path),
                "duration": native["duration"], "has_audio": native["has_audio"],
                "size": size}
    raw = run([FFPROBE, "-v", "error", "-print_format", "json",
               "-show_format", "-show_streams", str(path)])
    data = json.loads(raw or b"{}")
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"{path}: no video stream")
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    return {"path": str(path), "key": file_key(path),
            "duration": round(duration, 3),
            "has_audio": any(s.get("codec_type") == "audio" for s in data.get("streams") or []),
            "size": size}
