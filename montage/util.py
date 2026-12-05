"""Tiny helpers: process runners, content keys, JSON cache."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

FFMPEG = os.environ.get("MONTAGE_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("MONTAGE_FFPROBE", "ffprobe")


class MontageError(RuntimeError):
    pass


_SINK = None


def log(*args) -> None:
    line = " ".join(str(a) for a in args)
    print("[montage]", line, file=sys.stderr, flush=True)
    if _SINK is not None:
        _SINK(line)


def set_log_sink(sink) -> None:
    """Point log lines at a callback (the GUI's progress pane) as well as stderr."""
    global _SINK
    _SINK = sink


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


def run(cmd: list[str]) -> bytes:
    """Run a command, return stdout, raise MontageError with ffmpeg's last words."""
    try:
        proc = subprocess.run([str(c) for c in cmd], capture_output=True)
    except FileNotFoundError as exc:
        raise MontageError(f"missing binary: {cmd[0]}") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip().splitlines()[-4:]
        raise MontageError(f"{Path(str(cmd[0])).name} failed: {' | '.join(tail)}")
    return proc.stdout


def file_key(path: Path, sample: int = 4 << 20) -> str:
    """Cheap content key: size plus head/tail hash (no full-file read)."""
    size = path.stat().st_size
    digest = hashlib.sha1(str(size).encode())
    with path.open("rb") as fh:
        digest.update(fh.read(sample))
        if size > 2 * sample:
            fh.seek(-sample, os.SEEK_END)
            digest.update(fh.read(sample))
    return digest.hexdigest()[:16]


def key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load(dirpath: Path, name: str):
    path = Path(dirpath) / f"{name}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def save(dirpath: Path, name: str, payload) -> Path:
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    path = dirpath / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1))
    return path
