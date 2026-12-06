"""Tiny helpers: process runners, content keys, JSON cache."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

FFMPEG = os.environ.get("MONTAGE_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("MONTAGE_FFPROBE", "ffprobe")

ROOT = Path(__file__).resolve().parents[1]

# Builds are videos; everything a build writes as data (timelines, scored windows) lives in
# its own subfolder, so the two never mix in the output folder again.
OUT_DIR = Path("montage_out")
VIDEO_DIR = OUT_DIR / "video"
JSON_DIR = OUT_DIR / "json"
CACHE_JSON = "json"  # and the probe/scan cache keeps its JSON in one subfolder too

# The cache is the expensive half of a build (a whole library takes hours to decode), so its
# default root is the project's own folder, not the shell's working directory: a build started
# from anywhere reads the same index instead of silently re-scanning. ``MONTAGE_CACHE`` moves
# it. Resolved once here, like MONTAGE_FFMPEG, because a cached build looks up a cache path a
# few times per file and resolving the default each time cost 173 us apiece.
CACHE_DIR = Path(os.environ.get("MONTAGE_CACHE") or ROOT / "cache").expanduser().resolve()


def cache_root(cache=None) -> Path:
    """Absolute cache root: the argument if given, else the default resolved at import."""
    return Path(cache).expanduser().resolve() if cache else CACHE_DIR


class MontageError(RuntimeError):
    pass


def guard_output(path, sources) -> Path:
    """Refuse to use one of the source clips as a destination: footage is only ever read.

    Montages are written to ``montage_out`` and timelines beside it, but ``--output`` and
    ``--edl`` accept any path, and a destination that names a clip would have ffmpeg truncate
    a file the library cannot get back. Compared by resolved path, case-insensitively, so a
    clip reached through another spelling or a different casing is caught too; empty entries
    (an EDL with no music bed) are skipped rather than turned into a ``None`` path.
    """
    target = Path(path).expanduser()
    wanted = os.path.normcase(str(target.resolve()))
    for source in sources or ():
        if source and wanted == os.path.normcase(str(Path(source).expanduser().resolve())):
            raise MontageError(f"refusing to write {target}: that is a source clip")
    return target


class Cancelled(Exception):
    """The user stopped this run: unwind quietly instead of reporting a failure."""


_CANCEL = threading.Event()


def cancel() -> None:
    """Stop the current run: running commands kill their child on their next poll."""
    _CANCEL.set()


def cancel_clear() -> None:
    """Let the next run start; every build and scan clears an old stop first."""
    _CANCEL.clear()


def cancelled() -> bool:
    return _CANCEL.is_set()


def check_cancel() -> None:
    if _CANCEL.is_set():
        raise Cancelled("stopped")


_SINK = None
_BAR = ""  # the bar last drawn on stderr, so a log line can wipe it first
_BAR_LOCK = threading.Lock()


def bar_live() -> bool:
    """Whether a bar is on screen: a per-file detail line should stay out of its way."""
    return bool(_BAR)


def log(*args, echo: bool = True) -> None:
    """One progress line: stderr when ``echo``, and the GUI's pane either way."""
    global _BAR
    line = " ".join(str(a) for a in args)
    if echo:
        with _BAR_LOCK:  # a line printed beside the bar would be written over on redraw
            if _BAR:
                sys.stderr.write("\r" + " " * len(_BAR) + "\r")
                sys.stderr.flush()
                _BAR = ""
            print("[montage]", line, file=sys.stderr, flush=True)
    if _SINK is not None:
        _SINK(line)


def progress(done: int, total: int, label: str = "") -> None:
    """Draw ``[####------] 12/70 (17%) label`` over one stderr line.

    Only a terminal gets a bar: piped or redirected output -- a log file, the test suite --
    gets the per-file lines instead, which is what the count is for. Each call overwrites
    the last bar, and any ``log`` line wipes it before printing so the two never overlap.
    """
    global _BAR
    try:
        tty = sys.stderr.isatty()
    except (AttributeError, ValueError):  # no stderr (pythonw), or a closed one
        tty = False
    if not total or not tty:
        return
    width = 30
    filled = int(round(width * done / total))
    text = f"[{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({100 * done // total}%)"
    if label:  # one line, never wrapped: a wrapped bar cannot be overwritten by \r
        text = f"{text} {label}"[:shutil.get_terminal_size((80, 24)).columns - 1]
    with _BAR_LOCK:
        sys.stderr.write("\r" + text)
        sys.stderr.flush()
        _BAR = text


def set_log_sink(sink) -> None:
    """Point log lines at a callback (the GUI's progress pane) as well as stderr."""
    global _SINK
    _SINK = sink


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


def run(cmd: list[str]) -> bytes:
    """Run a command, return stdout, raise MontageError with ffmpeg's last words.

    The child is polled while it works, so :func:`cancel` kills a long decode instead of
    waiting for the file to finish; the call then ends with :class:`Cancelled`.
    """
    check_cancel()
    try:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise MontageError(f"missing binary: {cmd[0]}") from exc
    while True:
        try:  # communicate() resumes: output read so far is kept
            out, err = proc.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            if cancelled():
                proc.kill()  # the next pass reaps it, then check_cancel() unwinds
    check_cancel()  # a stop that landed while the command ran beats its output
    if proc.returncode != 0:
        tail = (err or b"").decode(errors="replace").strip().splitlines()[-4:]
        raise MontageError(f"{Path(str(cmd[0])).name} failed: {' | '.join(tail)}")
    return out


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


def json_dir(cache=None) -> Path:
    """The subfolder of a cache root that holds probe, scan and date JSON."""
    return cache_root(cache) / CACHE_JSON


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
