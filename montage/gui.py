"""Local browser GUI: python -m montage gui."""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import agent, edl as edlmod, library, pick, probe as probemod, render as rendermod
from .probe import VIDEO_EXT
from .util import (CACHE_DIR, FFMPEG, FFPROBE, JSON_DIR, VIDEO_DIR, Cancelled, cancel,
                    cancel_clear, have, key as hashkey, log, run, set_log_sink)
BINARIES = (FFMPEG, FFPROBE)  # honours MONTAGE_FFMPEG / MONTAGE_FFPROBE
STARTED = time.time()  # when this process imported the pipeline: later edits are not live
PACKAGE = Path(__file__).parent
_DIALOG_LOCK = threading.Lock()
MAX_LIST = 2000
MAX_DIRS = 4000
MAX_DEPTH = 6
CHUNK = 256 * 1024  # a player wants a few kilobytes of a 46 MB montage, never the file

# The pipeline's own log lines carry the counts the page needs for a progress bar and an
# estimate: one entry per file while it is scanned or read from the cache, one per clip
# while it renders, and the round marker that says which montage is being cut.
SCANNED = re.compile(r"(?:scanned|cached) (\d+)/(\d+):")
RENDERED = re.compile(r"clip (\d+)/(\d+) (?:rendered|cached)")
ROUND = re.compile(r"\[montage (\d+)/(\d+)\]")


def stale_code(since: float = STARTED, folder: Path = PACKAGE) -> list[str]:
    """Pipeline files edited after this process loaded them: a build still runs the old code.

    Python imports the pipeline once, so editing a module under a running server changes
    nothing until it restarts -- the trap that made a build silently use an older cache
    layout. The page shows these names as a warning.
    """
    try:
        changed = [p.name for p in Path(folder).glob("*.py") if p.stat().st_mtime > since]
    except OSError:  # a vanished package folder is not worth an error
        return []
    return sorted(changed)


def classic_page() -> str:
    """The UI as it was before the redesign, frozen in ``classic.html`` beside this module.

    ``/classic`` keeps serving it however much ``PAGE`` changes, so the familiar screen stays
    one URL away; that holds as long as the endpoints it calls keep working. A missing
    snapshot is an error: falling back to ``PAGE`` would serve the very page it exists to
    preserve.
    """
    return (PACKAGE / "classic.html").read_text(encoding="utf-8")


def _num(value, default: float, lo: float | None = None,
         hi: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if lo is not None:
        number = max(lo, number)
    return number if hi is None else min(hi, number)  # None leaves that end open


def _int(value, default: int, lo: int | None = None, hi: int | None = None) -> int:
    return int(round(_num(value, default, lo, hi)))


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """The first span of a ``Range`` header as (start, end), or None if unservable.

    Handles ``bytes=a-b``, ``bytes=a-`` and the suffix form ``bytes=-n``; a file of
    ``size`` bytes ends at ``size - 1``.
    """
    unit, _, spec = (header or "").partition("=")
    if unit.strip().lower() != "bytes" or not spec.strip():
        return None
    start_text, _, end_text = spec.split(",")[0].strip().partition("-")
    try:
        if not start_text:  # bytes=-500: the last 500 bytes
            length = int(end_text)
            return (max(0, size - length), size - 1) if 0 < length else None
        start = int(start_text)
        end = int(end_text) if end_text else size - 1
    except ValueError:
        return None
    if start < 0 or start >= size or end < start:
        return None
    return start, min(end, size - 1)


def _walk_videos(root: Path) -> list[Path]:
    """Bounded recursive scan: hides dotfiles and caps depth, folders and results."""
    base = len(root.parts)
    found: list[Path] = []
    for visited, (dirpath, dirnames, filenames) in enumerate(os.walk(root), start=1):
        depth = len(Path(dirpath).parts) - base
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".")) if depth < MAX_DEPTH else []
        for name in sorted(filenames):
            if Path(name).suffix.lower() in VIDEO_EXT:
                found.append(Path(dirpath) / name)
        if len(found) >= MAX_LIST or visited >= MAX_DIRS:
            break
    return found


def listing(path: str | None, deep: bool = True, orientation: str = "any") -> dict:
    """Subfolders plus video files only: the scan behind the picker.

    ``orientation`` filters using metadata: the date cache answers for free and anything
    unknown is probed once (bounded pool), so the first vertical scan of a large folder
    takes a few seconds and every later one is instant.
    """
    target = Path(path or ".").expanduser()
    if not target.is_absolute():
        target = Path.cwd() / target
    target = target.resolve()
    if not target.is_dir():
        raise ValueError(f"not a folder: {target}")

    dirs = sorted(p.name for p in target.iterdir() if p.is_dir() and not p.name.startswith("."))
    if deep:
        files = _walk_videos(target)
    else:
        files = sorted(p for p in target.iterdir()
                       if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    videos = [{"name": p.name, "rel": str(p.relative_to(target)), "path": str(p),
               "size": _size(p), "excluded": library.excluded(p)}
              for p in files[:MAX_LIST]]

    probe = orientation not in (None, "", "any")
    known = library.Library().orientation_map(
        [Path(v["path"]) for v in videos], probe=probe)
    counts = {"vertical": 0, "horizontal": 0, "unknown": 0}
    shown = []
    for video in videos:
        kind = known.get(video["path"])
        video["orientation"] = kind
        if kind == "vertical":
            counts["vertical"] += 1
        elif kind in ("landscape", "square"):
            counts["horizontal"] += 1
        else:
            counts["unknown"] += 1
        if probe and not library.matches({"orientation": kind}, orientation):
            continue
        shown.append(video)
    return {"path": str(target), "parent": str(target.parent), "dirs": dirs,
            "videos": shown, "deep": deep, "orientation": orientation, "counts": counts}


def _dialog(call):
    """Run one Explorer dialog on a hidden Tk root owned by this thread."""
    if not _DIALOG_LOCK.acquire(blocking=False):
        raise ValueError("a file dialog is already open")
    try:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as exc:
            raise ValueError("this Python has no tkinter; type the path instead") from exc
        # Tk interpreters belong to the thread that made them: one root per request,
        # created, driven and destroyed here, never shared with another handler thread.
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            raise ValueError("no desktop here; run the server on the machine with the videos") from exc
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            return call(filedialog)
        finally:
            root.destroy()
    finally:
        _DIALOG_LOCK.release()


def _pick_videos() -> list[str]:
    """Explorer's file dialog, opened by the process that can see the files."""
    patterns = " ".join(f"*{ext}" for ext in sorted(VIDEO_EXT))
    chosen = _dialog(lambda d: d.askopenfilenames(
        title="Choose video files", filetypes=[("Video files", patterns)]))
    return [str(p) for p in chosen or [] if Path(str(p)).suffix.lower() in VIDEO_EXT]


def _pick_folder() -> str | None:
    """Explorer's folder dialog, opened once: one folder per click."""
    picked = _dialog(lambda d: d.askdirectory(title="Choose a folder of videos"))
    return str(Path(picked).resolve()) if picked else None


def _music(value) -> str | None:
    """The music bed a request named: an existing file, or an error."""
    music = value or None
    if music:
        music = str(Path(music).expanduser().resolve())
        if not Path(music).is_file():
            raise ValueError(f"music file not found: {music}")
    return music


def _shape(payload: dict, orientation: str) -> dict:
    """The output size for this request: the orientation's default unless the page set one."""
    shape = pick.shape_for(orientation)
    if payload.get("width") or payload.get("height"):
        fit = payload.get("fit") if payload.get("fit") in ("pad", "fill") else shape["fit"]
        shape = {"width": _int(payload.get("width"), shape["width"], 240, 4096),
                 "height": _int(payload.get("height"), shape["height"], 240, 4096),
                 "fit": fit}
    return shape


def job_config(payload: dict) -> tuple[list[str], dict, str | None]:
    """Validate a GUI request into agent.run arguments."""
    sources = [str(Path(s).expanduser().resolve()) for s in payload.get("sources") or []]
    if not sources:
        raise ValueError("select at least one video file")
    for source in sources:
        if not Path(source).is_file():
            raise ValueError(f"not a file: {source}")

    music = _music(payload.get("music"))

    cfg = {
        "target": _num(payload.get("target"), 45.0, 2.0, 3600.0),
        "per_source": int(_num(payload.get("per_source"), 2, 1, 50)),
        "min_dur": _num(payload.get("min_dur"), 2.0, 0.5, 30.0),
        "max_dur": _num(payload.get("max_dur"), 8.0, 1.0, 60.0),
        "width": int(_num(payload.get("width"), 1920, 240, 4096)),
        "height": int(_num(payload.get("height"), 1080, 240, 4096)),
        "fit": payload.get("fit") if payload.get("fit") in ("pad", "fill") else "pad",
        "montages": _int(payload.get("montages"), 1, 1, 6),
    }
    cfg["max_dur"] = max(cfg["max_dur"], cfg["min_dur"])
    return sources, cfg, music


def run_config(payload: dict) -> tuple[list[dict], str | None]:
    """Route a page request to the queue: a date pick, a random draw, or chosen files.

    One place decides, so a new mode cannot be understood by ``date_config`` and still be
    turned away here -- the bug that made "every ready day" answer "select at least one
    video file".
    """
    mode = (payload.get("mode") or "files").lower()
    if mode in DATE_MODES:
        return date_config(payload)
    if mode == "random":
        return random_config(payload)
    sources, cfg, music = job_config(payload)
    span = library.span_of(sources) or "montage"
    return [{"sources": sources, "cfg": cfg,
             "out": VIDEO_DIR / f"{span}_montage.mp4",
             "timeline": JSON_DIR / f"{span}_montage.edl.json",
             "asr": bool(payload.get("asr")),
             "laugh": bool(payload.get("laugh")),
             "label": "selection"}], music


def _check_roots(value) -> list[str]:
    """One or more folders, given as a list or a semicolon/comma separated string."""
    items = value if isinstance(value, (list, tuple)) else [value]
    roots = [str(Path(part.strip()).expanduser())
             for item in items
             for part in str(item or "").replace(";", ",").split(",") if part.strip()]
    if not roots:
        raise ValueError("give at least one folder to scan")
    for root in roots:
        if not Path(root).is_dir():
            raise ValueError(f"not a folder: {root}")
    return roots


class Scan:
    """The library scan a request is running, for the page's bar.

    The dates panel asks for a whole folder at once, and that reply only lands once every
    new file has been probed: seconds a folder with no count to show. The page polls this
    beside the request instead of waiting for the answer.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = self.total = 0

    def begin(self) -> None:
        with self.lock:
            self.done = self.total = 0

    def step(self, done: int, total: int, _label: str = "") -> None:
        with self.lock:
            self.done, self.total = done, total

    def clear(self) -> None:
        with self.lock:
            self.done = self.total = 0

    def snapshot(self) -> dict | None:
        """What the page's bar needs while files are probed, or None when nothing is."""
        with self.lock:
            if not self.total:
                return None
            return {"phase": "probing", "done": self.done, "total": self.total}


def library_view(root_text, months=None, orientation: str = "any",
                 progress=None) -> dict:
    """Months and days with counts, for the Dates panel.

    ``months`` is the panel's ticked months -- one, several, or none for the newest -- and
    ``days`` are the days those months hold together, oldest first.

    ``progress`` gets one call per file the first scan has to probe, so the page can draw
    a bar while it waits for the reply.
    """
    roots = _check_roots(root_text)
    lib = library.Library(progress=progress)
    entries = lib.entries(roots)
    probed = lib.probed  # 0 when the cache answered every file
    held = library.month_summary(entries, orientation)
    if not held:
        return {"roots": roots, "total": 0, "months": [], "picked": [], "days": [],
                "date_sources": {}, "probed": probed}
    wanted = library.parse_months(months) if months else [held[-1]["month"]]
    table = library.census(entries, orientation=orientation)
    days = [{"day": day, "total": row["total"], "vertical": row["vertical"],
             "horizontal": row["horizontal"] + row["square"],
             "ready": library.day_ready(row["total"]),  # so the page never holds the rule
             "minutes": round(row["duration"] / 60, 1)}
            for month in wanted for day, row in table.get(month, {}).items()]
    days.sort(key=lambda row: row["day"])
    return {"roots": roots, "total": len(entries), "months": held, "picked": wanted,
            "days": days, "date_sources": library.dates_summary(entries), "probed": probed}


DATE_MODES = ("day", "month", "days")  # the three ways the dates panel asks for a build
# months of day marks the map keeps, besides the month the run itself names
DAYS_KEEP = 2


def ready_days(entries: list[dict], months, orientation: str = "any") -> list[str]:
    """The days worth a day montage in one month or several, oldest first.

    The panel's own rule -- it prints "day-ready" for these: at least three videos. A thinner
    day is still buildable by its own button, which forces the check, but "every ready day"
    never sweeps one up.
    """
    ready: set[str] = set()
    for month in library.parse_months(months):
        days = library.by_day(entries, month, orientation)
        ready |= {day for day, items in days.items() if library.day_ready(len(items))}
    return sorted(ready)


def _date_job(picks: list[dict], stem: str, suffix: str, orientation: str,
              per_source: int, target: float | None, payload: dict) -> dict:
    """One date build as a job: its picks, its shape, and a file named for its span."""
    cfg = {"target": target or len(picks) * pick.SECONDS_PER_VIDEO,
           "per_source": per_source, "montages": _int(payload.get("montages"), 1, 1, 6),
           "chrono": True, **_shape(payload, orientation)}
    span = library.span(p["day"] for p in picks) or stem
    out = VIDEO_DIR / f"{span}_{suffix}.mp4"
    days = {p["day"] for p in picks}
    return {"sources": [p["path"] for p in picks], "cfg": cfg, "out": out,
            "timeline": JSON_DIR / f"{out.stem}.edl.json",
            "day": next(iter(days)) if len(days) == 1 else None,  # a sweep shows each day
            "asr": bool(payload.get("asr")), "laugh": bool(payload.get("laugh")),
            "label": f"{span} {orientation} ({len(picks)} file(s))"}


def date_config(payload: dict) -> tuple[list[dict], str | None]:
    """Resolve a day/month/every-ready-day request into build jobs -- two when splitting."""
    mode = (payload.get("mode") or "").lower()
    if mode not in DATE_MODES:
        raise ValueError(f"unknown mode: {mode!r}")
    roots = _check_roots(payload.get("roots") or payload.get("root") or "")
    entries = library.Library().entries(roots)
    if not entries:
        raise ValueError(f"no videos found in {', '.join(roots)}")

    music = _music(payload.get("music"))

    orient = str(payload.get("orientation") or "any")
    split = bool(payload.get("split"))
    orientations = ["vertical", "horizontal"] if split else [orient]
    per_source = _int(payload.get("per_source"), 2, 1, 50)
    target = float(payload.get("target") or 0) or None
    undecided = payload.get("videos")
    # only None or a blank string means every file; a typed 0 or -3 reaches the picker as
    # typed, so the refusal can name it back instead of turning it into "all" or a clamp
    blank = undecided is None or (isinstance(undecided, str) and not undecided.strip())
    videos = None if blank else _int(undecided, 0)
    max_clips = _int(payload.get("max_clips"), 10, 1, 200)

    # the ticked months, parsed once: a day build names its day instead
    wanted = library.parse_months(payload.get("months") or payload.get("month") or "") \
        if mode != "day" else []
    jobs: list[dict] = []
    for orientation in orientations:
        try:
            if mode == "days":  # one job per ready day: the press that used to be 20 presses
                ready = ready_days(entries, wanted, orientation)
                if not ready:
                    raise ValueError(f"no day in {' + '.join(wanted)} has at least "
                                     f"{library.DAY_READY} videos")
                for day in ready:
                    picks = pick.day_picks(entries, day, max_clips=max_clips,
                                           orientation=orientation, force=True)
                    jobs.append(_date_job(picks, day, "day" if not split else orientation,
                                          orientation, per_source, target, payload))
                log(f"ready days {orientation}: {len(ready)} job(s) for {' + '.join(wanted)}")
                continue
            if mode == "day":
                day = library.parse_day(str(payload.get("date") or ""))
                picks = pick.day_picks(entries, day, max_clips=max_clips,
                                       orientation=orientation,
                                       force=bool(payload.get("force")))
                jobs.append(_date_job(picks, day, orientation if split else "day",
                                      orientation, per_source, target, payload))
            else:
                picks = pick.month_spread(entries, wanted, videos=videos,
                                          orientation=orientation)
                jobs.append(_date_job(picks, wanted[0], orientation if split else "spread",
                                      orientation, per_source, target, payload))
        except ValueError as exc:
            if not split:
                raise
            log(f"{orientation}: {exc}")
            continue
    if not jobs:
        raise ValueError(f"nothing to build for {payload.get('date') or ', '.join(wanted)}")
    return jobs, music


def _cached_pool(roots: list[str]) -> list[Path]:
    """Files under these folders whose windows are saved, with one long enough to cut."""
    found: dict[str, Path] = {}
    for root in roots:
        for path in _walk_videos(Path(root).resolve()):
            if str(path) in found or library.excluded(path):
                continue
            windows = agent.cached_windows(path, window_max=pick.RANDOM_WINDOW)
            if windows and any(float(w.get("dur") or 0) >= pick.RANDOM_CLIP_SECONDS
                               for w in windows):
                found[str(path)] = path
    return sorted(found.values(), key=str)


def random_config(payload: dict) -> tuple[list[dict], str | None]:
    """Ten files drawn at random from those already scanned: six seconds from each.

    Nothing is analyzed: every file offered here has its windows in the cache, so a press is
    a draw, a short selection pass and a render. The draw is fresh every time -- ``seed``
    exists for tests to pin it, not for the page.
    """
    roots = _check_roots(payload.get("roots") or payload.get("root") or "")
    music = _music(payload.get("music"))

    pool = _cached_pool(roots)
    if len(pool) < pick.RANDOM_VIDEOS:
        raise ValueError(f"{len(pool)} video(s) in {', '.join(roots)} have signals scanned; "
                         f"a random montage needs {pick.RANDOM_VIDEOS} - build over them once")
    seed = payload.get("seed")
    rng = random.Random(int(seed)) if seed not in (None, "") else random.Random()
    picks = rng.sample(pool, pick.RANDOM_VIDEOS)

    cfg = {"target": pick.RANDOM_VIDEOS * pick.RANDOM_CLIP_SECONDS, "per_source": 1,
           "min_dur": pick.RANDOM_CLIP_SECONDS, "max_dur": pick.RANDOM_CLIP_SECONDS,
           "tol": 0.0, "window_max": pick.RANDOM_WINDOW,
           "strict_window": True,  # a cut may use a shorter window, never run past it
           **_shape(payload, "any")}
    base = time.strftime("random_%Y%m%d-%H%M%S")
    stem, number = base, 2
    while ((VIDEO_DIR / f"{stem}.mp4").exists()
           or (JSON_DIR / f"{stem}.edl.json").exists()):
        stem, number = f"{base}_{number}", number + 1  # a press is a new file, never a rewrite
    return [{"sources": [str(p) for p in picks], "cfg": cfg,
             "out": VIDEO_DIR / f"{stem}.mp4", "timeline": JSON_DIR / f"{stem}.edl.json",
             "asr": False, "laugh": False,
             "label": f"random ({len(picks)} file(s))"}], music


def _edl_file(name: str) -> Path:
    """The timeline a page named: only its file name is used, and it must be in montage_out/json.

    The page hands over the path it was given, Windows separators and all, so this takes the
    last part of it and looks in one folder -- a name can never point anywhere else.
    """
    leaf = Path(str(name or "").replace("\\", "/")).name
    path = (JSON_DIR / leaf).resolve()
    if path.parent != JSON_DIR.resolve() or not path.is_file():
        raise ValueError(f"no timeline named {name}")
    return path


def clips_view(name: str) -> dict:
    """One finished timeline as the trim editor wants it: a numbered row per clip.

    Each row also carries what a rebuild may use -- how long its source file is, and the cuts of
    that file either side of it -- so the page can work out the length an edit will reach
    without asking ffprobe itself. Sources are numbered rather than named: the page needs to
    know which cuts share a file, not where the files are.
    """
    path = _edl_file(name)
    edl = edlmod.load(path)
    clips = edl.get("clips") or []
    if not clips:
        raise ValueError(f"{name} has no clips")
    ends = {}  # a file that is gone or unreadable can only promise up to its own last cut
    for clip in clips:
        ends[clip["src"]] = max(ends.get(clip["src"], 0.0), clip["out"])
    for src in ends:
        try:
            ends[src] = _span(src) or ends[src]
        except (ValueError, OSError, RuntimeError):
            pass
    index = {src: i for i, src in enumerate(sorted(ends))}
    return {"edl": path.name,
            "clips": [{"id": c["id"], "index": i + 1, "name": Path(c["src"]).name,
                       "src": index[c["src"]], "in": c["in"], "out": c["out"],
                       "dur": c["dur"], "span": ends[c["src"]],
                       "thumb": f"/thumb/{path.name}/{c['id']}.jpg"}
                      for i, c in enumerate(clips)]}


# The ``_vN`` a trim gave a name, plus any numbers the old code stacked after it, so a trim
# of ``spread_v2_v2`` heals back into the one series rather than growing it.
TRIMMED = re.compile(r"(?:_v\d+)*_v(\d+)$")
MAX_EXTEND = 30.0  # one clip of one edit, in seconds: past this the ask is a new montage
MIN_KEEP = 1.0     # what a cut keeps of itself when it gives room back: less is a sliver


def _window(clip: dict, start: float, end: float,
            low: float, high: float) -> tuple[float, float]:
    """The cut's in/out moved by what each end asked for: outward, or back into itself.

    A growing side stops at the room it has instead of borrowing from the other, so lengthening
    the head never moves the tail. A side that gives room back keeps MIN_KEEP of the cut, so the
    seconds it hands its neighbour still belong to a clip; a cut already shorter than that keeps
    itself, since a negative ask must never lengthen one.
    """
    head, tail = clip["in"], clip["out"]
    keep = min(MIN_KEEP, tail - head)
    if start >= 0:
        head -= min(start, max(0.0, head - low))
    else:
        head = min(clip["in"] - start, tail - keep)
    if end >= 0:
        tail += min(end, max(0.0, high - tail))
    else:
        tail = max(tail + end, head + keep)
    return round(head, 3), round(tail, 3)


def _sides(asked, clip_id) -> tuple[float, float]:
    """What one clip was asked to gain at its start and at its end, in seconds.

    A negative ask is a cut made shorter: it gives those seconds back to the cuts beside it.
    """
    if not isinstance(asked, dict):
        raise ValueError(f"clip {clip_id}: ask per end with start and/or end, not {asked!r}")
    sides = []
    for side in ("start", "end"):
        try:
            seconds = float(asked.get(side) or 0.0)
        except (TypeError, ValueError):
            raise ValueError(f"clip {clip_id} {side}: {asked.get(side)!r} is not seconds")
        sides.append(max(-MAX_EXTEND, min(seconds, MAX_EXTEND)))
    return sides[0], sides[1]


def _limits(clips: list[dict], clip: dict, span: float) -> tuple[float, float]:
    """Where this cut has to stop: the file's own ends, and the cuts either side of it."""
    low, high = 0.0, span
    for other in clips:
        if other is clip or other["src"] != clip["src"]:
            continue
        if other["out"] <= clip["in"] + 1e-6:
            low = max(low, other["out"])
        elif other["in"] >= clip["out"] - 1e-6:
            high = min(high, other["in"])
    return low, high


def _span(src: str) -> float:
    """One source file's own length, from the probe cache when it is already there."""
    return float((probemod.saved(src) or probemod.probe(src)).get("duration") or 0.0)


def _spans(sources: set[str]) -> dict[str, float]:
    """Each source file's own length, from the probe cache when it is already there."""
    return {src: _span(src) for src in sources}


def trim_config(name: str, drop, extend=None) -> tuple[dict, Path, Path]:
    """A finished timeline edited into a new montage: ticked clips out, others lengthened.

    ``extend`` maps a clip id to the seconds to add at its ``start`` and at its ``end``, each
    kept inside what the source file holds and what the remaining cuts of that file leave free,
    so lengthening one moment cannot eat a neighbouring one or repeat it.
    """
    source = _edl_file(name)
    edl = edlmod.load(source)
    clips = edl.get("clips") or []
    ids = {clip["id"] for clip in clips}
    dropped = {str(item) for item in drop or ()}
    asks: dict[str, tuple[float, float]] = {}
    for clip_id, asked in (extend or {}).items():
        sides = _sides(asked, clip_id)
        if any(sides):  # a box left at 0 is no ask
            asks[str(clip_id)] = sides
    unknown = (dropped | set(asks)) - ids
    if unknown:
        raise ValueError(f"no clip {', '.join(sorted(unknown))} in {source.name}")
    if dropped & set(asks):
        raise ValueError("a clip that is ticked to drop cannot also be lengthened")
    if not dropped and not asks:
        raise ValueError("tick a clip to drop, or ask for more seconds from one "
                         "(a negative number gives some back)")
    kept = [dict(clip) for clip in clips if clip["id"] not in dropped]
    if not kept:
        raise ValueError("every clip was ticked; keep at least one")
    grown = shrunk = 0
    if asks:
        spans = _spans({clip["src"] for clip in kept if clip["id"] in asks})
        asked_for = granted = given_back = 0.0
        # A cut that gives room back moves first, so the cut that grows into that room sees it.
        order = [c for c in kept if c["id"] in asks and min(asks[c["id"]]) < 0]
        order += [c for c in kept if c["id"] in asks and min(asks[c["id"]]) >= 0]
        for clip in order:
            sides = asks[clip["id"]]
            low, high = _limits(kept, clip, spans.get(clip["src"], 0.0))
            head, tail = _window(clip, sides[0], sides[1], low, high)
            was_in, was_out, was = clip["in"], clip["out"], clip["dur"]
            if abs(head - was_in) < 1e-6 and abs(tail - was_out) < 1e-6:  # hemmed in
                log(f"clip {clip['id']}: no room to move {was:.1f}s either way")
                continue
            clip["in"], clip["out"] = head, tail
            clip["dur"] = round(tail - head, 3)
            if clip["dur"] > was:
                grown += 1
            else:
                shrunk += 1
            asked_for += sum(side for side in sides if side > 0)
            granted += max(0.0, clip["dur"] - was)
            given_back += max(0.0, was - clip["dur"])
        if not dropped and not grown and not shrunk:
            raise ValueError("nothing would move: the footage ends there, or the cut is already "
                             "down to a clip")
        if granted and asked_for - granted > 0.05:
            log(f"{granted:.1f}s of the {asked_for:.1f}s asked for fit: the rest would leave "
                "the file or run into another cut of it")
        if given_back > 0.05:
            log(f"{given_back:.1f}s given back by {shrunk} cut(s), free for the cuts beside them")
    for index, clip in enumerate(kept):
        clip["id"] = f"c{index:02d}"
    stem = source.name.removesuffix(".edl.json")
    seen = TRIMMED.search(stem)  # a trim of a trim is the next number: _v2 becomes _v3
    base = stem[:seen.start()] if seen else stem
    number = int(seen.group(1)) + 1 if seen else 2  # an untrimmed name starts at _v2
    while ((VIDEO_DIR / f"{base}_v{number}.mp4").exists()
           or (JSON_DIR / f"{base}_v{number}.edl.json").exists()):
        number += 1  # every rebuild is its own file: the earlier cuts stay untouched
    out = VIDEO_DIR / f"{base}_v{number}.mp4"
    timeline = JSON_DIR / f"{base}_v{number}.edl.json"
    edits = []
    if dropped:
        edits.append(f"dropped {len(clips) - len(kept)} clip(s)")
    if grown:
        edits.append(f"extended {grown} clip(s)")
    if shrunk:
        edits.append(f"shortened {shrunk} clip(s)")
    meta = dict(edl.get("meta") or {})
    meta["trimmed"] = f"{' and '.join(edits)} from {source.name}"
    return {**edl, "clips": kept, "meta": meta}, out, timeline


def _cut(edl_name: str, clip_id: str) -> dict:
    """One cut of a timeline, found by the id the page was given."""
    clip = next((c for c in edlmod.load(_edl_file(edl_name)).get("clips") or []
                 if c["id"] == clip_id), None)
    if clip is None:
        raise ValueError(f"no clip {clip_id} in {edl_name}")
    return clip


def source_file(edl_name: str, clip_id: str) -> Path:
    """The footage one cut came from: what the panel plays instead of guessing at the ask."""
    path = Path(_cut(edl_name, clip_id)["src"])
    if not path.is_file():
        raise ValueError(f"{path.name} is gone; that cut cannot be played back")
    return path


def _thumb(edl_name: str, clip_id: str) -> Path:
    """One frame from a clip of a timeline, cached so a rebuild does not re-extract it."""
    clip = _cut(edl_name, clip_id)
    folder = CACHE_DIR / "thumbs"
    out = folder / f"{hashkey('thumb1', clip['src'], clip['in'])}.jpg"
    if not out.exists():
        folder.mkdir(parents=True, exist_ok=True)
        run([FFMPEG, "-v", "error", "-y", "-ss", f"{max(0.0, float(clip['in'])):.3f}",
             "-i", clip["src"], "-frames:v", "1", "-vf", "scale=160:-2",
             "-q:v", "4", str(out)])
    return out


LAST_FILE = CACHE_DIR / "last_build.json"  # the finished build a reload should still show


def _narrowed(record: dict) -> dict | None:
    """The record narrowed to the montages still on disk, counted again as they stand.

    Each card keeps its own part, so a build whose first montage went shows the second one's
    numbers. The record itself comes back when every file is still there, and None when the
    disk holds none of them.
    """
    parts = record["report"].get("parts")
    parts = parts if isinstance(parts, list) else []
    alive = [(name, parts[i] if i < len(parts) and isinstance(parts[i], dict) else {})
             for i, name in enumerate(record["outputs"]) if (VIDEO_DIR / name).is_file()]
    if len(alive) == len(record["outputs"]):
        return record  # nothing has gone: the record is used as it was saved
    if not alive:
        return None  # the folder holds none of it: the caller falls back
    kept = [part for _, part in alive]
    return {"report": {**record["report"],
                       "clips": sum(int(part.get("clips") or 0) for part in kept),
                       "duration": round(sum(float(part.get("duration") or 0.0)
                                             for part in kept), 2),
                       "target": round(sum(float(part.get("target") or 0.0)
                                           for part in kept), 2),
                       "montages": len(kept), "requested": len(kept), "parts": kept},
            "outputs": [name for name, _ in alive],
            "state": record["state"], "days": record["days"]}


def _newest_on_disk(days: dict) -> dict | None:
    """The freshest montage the folder still holds as a one-card record, or None if empty.

    Its numbers come from the timeline saved beside it, so the card reads -- and edits --
    like any other; a montage with no timeline beside it still shows, without that button.
    """
    newest = max(VIDEO_DIR.glob("*.mp4"), key=lambda path: path.stat().st_mtime, default=None)
    if newest is None:
        return None
    timeline = JSON_DIR / f"{newest.stem}.edl.json"
    try:
        edl = edlmod.load(timeline)
    except (OSError, ValueError):  # no timeline to read: the video alone is still a build
        edl = {}
    clips = len(edl.get("clips") or [])
    part = {"label": "trimmed" if (edl.get("meta") or {}).get("trimmed") else "",
            "montage": 1, "of": 1, "clips": clips,
            "duration": edlmod.duration(edl),  # zero with no timeline to read
            "target": float(edl.get("target") or 0.0),
            "output": newest.name, "edl": str(timeline) if clips else ""}
    return {"report": {"clips": clips, "duration": round(part["duration"], 2),
                       "target": part["target"], "montages": 1, "requested": 1,
                       "parts": [part], "failed": []},
            "outputs": [newest.name], "state": "done", "days": days}


def _present(record: dict | None) -> dict | None:
    """The record as the disk still supports it, falling back to the newest montage there.

    A file deleted outside the server used to leave the page a summary with no player behind
    it. With nothing the record names left, the newest montage in the folder is shown
    instead; an empty folder says None, and the page keeps its panel hidden.
    """
    if not record:
        return None
    narrowed = _narrowed(record)
    return narrowed if narrowed is not None else _newest_on_disk(record["days"])


def _read_last() -> dict | None:
    """The run this server finished last time: what it made, how it ended, and its days.

    A reload used to lose the result with the process: the montage stayed in montage_out
    while the page came back empty. Anything unexpected in the record is ignored rather
    than breaking the status poll that reads it. Deleting a montage by hand leaves the
    record stale, so what it still describes is settled here, and written back once: from
    then on it names files that are there.
    """
    try:
        record = json.loads(LAST_FILE.read_text(encoding="utf-8"))
        report, names = record["report"], record["outputs"]
    except (OSError, ValueError, TypeError, KeyError):  # missing, unreadable, not a record
        return None
    if not isinstance(report, dict) or not isinstance(names, list):
        return None
    state, days = record.get("state"), record.get("days")
    saved = {"report": report,
             "outputs": [name for name in names if isinstance(name, str)],
             # a record kept before the outcome was names it as finished, which it always was
             "state": state if isinstance(state, str) else "done",
             "days": days if isinstance(days, dict) else {}}
    shown = _present(saved)
    if shown is not None and shown is not saved:
        _write_last(shown)  # the record heals once, then names files that are there
    return shown


def _write_last(record: dict) -> None:
    """Save a finished build, so a reload -- and the restart behind it -- still shows it."""
    try:
        LAST_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAST_FILE.write_text(json.dumps(record), encoding="utf-8")
    except OSError:
        pass  # a read-only cache must not fail a build that already rendered


def _output_urls(names: list[str]) -> list[str]:
    """One URL per montage still on disk; the mtime query stops the player using an old copy."""
    return [f"/output/{name}?v={int((VIDEO_DIR / name).stat().st_mtime)}"
            for name in names if (VIDEO_DIR / name).is_file()]


class Job:
    """One build at a time, with the pipeline's log lines streamed to the page."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = "idle"
        self.lines: list[str] = []
        self.report: dict | None = None
        self.error: str | None = None
        self.output: str | None = None
        self.outputs: list[str] = []
        # timer and progress: set by start(), fed by the log lines in append()
        self.job_started: float | None = None
        self.finished: float | None = None
        self.phase = ""            # "scanning" or "rendering"
        self.done = self.total = 0  # counts in the current phase
        self.eta: float | None = None  # seconds left in this phase, all montages included
        self.round = (0, 0)        # (this montage, of) while rendering
        self._base = (0.0, 0)      # (time, count) when the current phase was first seen
        self.days: dict[str, str] = {}  # a dates-panel sweep: each day's state, queued at first
        self.last: dict | None = None   # the build before this one, kept on disk for a reload

    def _begin(self) -> None:
        """Clear the pane for a new job, whichever worker is about to run."""
        cancel_clear()  # a stop from the last run must not kill this one
        with self.lock:
            self.state, self.lines = "running", []
            self.report = self.error = self.output = None
            self.outputs = []
            self.job_started, self.finished = time.time(), None
            self.phase, self.done, self.total = "", 0, 0
            self.eta, self.round = None, (0, 0)
            # self.days keeps the last run's marks: a run only marks the days it names

    def restore(self) -> None:
        """Pick up the run this server finished last time, and the days its sweep covered.

        The record beside the cache is the only thing that outlives the process: the page
        draws that build from it and marks the days the sweep built, failed or never
        reached.
        """
        self.last = _read_last()
        if self.last:
            self.days = dict(self.last["days"])

    def _bound_days(self, jobs: list[dict]) -> None:
        """Cut the marks of months older than the newest DAYS_KEEP, keeping the run's own.

        The map would otherwise hold every month ever swept and ride into the record on
        each publish. The run's month survives the cut however old it is, so a build of
        an old month cannot erase the day it just built.
        """
        own = {job["day"][:7] for job in jobs if job.get("day")}
        with self.lock:
            months = sorted({day[:7] for day in self.days})
            keep = set(months[-DAYS_KEEP:]) | own
            self.days = {day: state for day, state in self.days.items() if day[:7] in keep}

    def start(self, jobs: list[dict], music: str | None) -> None:
        """Queue one or more builds (a split orientation run is two) on a worker thread."""
        self._begin()
        # a sweep owns its days from the first poll: queued is a state the panel draws, and
        # _settle_days turns a day it never reached into "skipped". A trim or a random cut
        # names no day, so it leaves the other days' marks standing.
        for job in jobs:
            self._day(job.get("day"), "queued")
        self._bound_days(jobs)
        threading.Thread(target=self._work, args=(jobs, music), daemon=True).start()

    def start_trim(self, edl: dict, out: Path, timeline: Path,
                   label: str = "trimmed") -> None:
        """Render an edited timeline through the same pane, as its own job."""
        self._begin()
        threading.Thread(target=self._trim_work, args=(edl, out, timeline, label),
                         daemon=True).start()

    def _work(self, jobs: list[dict], music: str | None) -> None:
        parts: list[dict] = []
        names: list[str] = []
        made = asked = 0
        failed: list[dict] = []  # jobs that threw: a sweep marks that day and moves on
        current = None  # the day this sweep is on, for the panel's per-day state
        try:
            bed = {"file": music, "offset": 0.0, "volume": 0.45} if music else None
            for index, job in enumerate(jobs):
                current = job.get("day")
                self._day(current, "building")
                label = job.get("label") or "montage"  # the day, its orientation and its count
                log(f"--- {label}")
                try:
                    report = agent.run(job["sources"], cfg=job["cfg"], out=job["out"],
                                       timeline=job["timeline"], music=bed,
                                       use_asr=bool(job.get("asr")),
                                       use_laugh=bool(job.get("laugh")))
                except Cancelled:
                    raise  # the stop button ends the sweep, not one day of it
                except Exception as exc:  # one day's failure is not the sweep's
                    log(f"{label} failed: {exc}")
                    self._day(current, "failed")
                    failed.append({"label": label, "error": str(exc)})
                    continue
                produced = [p.get("output") for p in report.get("parts") or []
                            if p.get("output")]
                if not produced and report.get("output"):
                    produced = [report["output"]]
                names.extend(Path(str(item)).name for item in produced)
                made += report.get("montages", 1)
                asked += report.get("requested", report.get("montages", 1))
                # one entry per montage, so the page can show every cut on its own
                for i, sub in enumerate(report.get("parts") or []):
                    parts.append({"label": job.get("label"),
                                  "montage": sub.get("montage", i + 1),
                                  "of": report.get("requested", 1),
                                  "clips": sub["clips"], "duration": sub["duration"],
                                  "target": sub["target"], "edl": sub.get("edl"),
                                  "output": (Path(str(produced[i])).name
                                             if len(produced) > i else None)})
                # a split run builds the same day twice: only its last job finishes the day
                if current and not any(other.get("day") == current for other in jobs[index + 1:]):
                    self._day(current, "done")
            # a sweep that marked days failed still finished: only nothing at all is an error
            error = failed[0]["error"] if failed and not names else None
            self._publish(parts, names, made, asked, "error" if error else "done",
                          error=error, failed=failed)
        except Cancelled:  # the page's stop button: keep what finished, no error
            log("stopped")
            self._settle_days(current, "stopped")
            self._publish(parts, names, made, asked, "stopped")
        except Exception as exc:  # surface the failure, and keep what did render
            self._settle_days(current, "failed")
            self._publish(parts, names, made, asked, "error", error=str(exc))

    def _trim_work(self, edl: dict, out: Path, timeline: Path, label: str) -> None:
        """Write the edited timeline, render it, and hand the page the new file."""
        try:
            log(f"--- {edl['meta'].get('trimmed') or 'edited'}")
            path = edlmod.save(edl, timeline)
            output = rendermod.render(edl, out)
            part = {"label": label, "montage": 1, "of": 1,
                    "clips": len(edl["clips"]), "duration": edlmod.duration(edl),
                    "target": float(edl.get("target") or 0.0),
                    "output": Path(str(output)).name, "edl": str(path)}
            self._publish([part], [part["output"]], 1, 1, "done")
        except Cancelled:  # the stop button: nothing new to keep
            log("stopped")
            self._publish([], [], 0, 0, "stopped")
        except Exception as exc:  # nothing new to keep, but the page says why
            self._publish([], [], 0, 0, "error", error=str(exc))

    def _day(self, day: str | None, state: str) -> None:
        """One day of a sweep changed state; a build that spans weeks names no single day."""
        if not day:
            return
        with self.lock:
            self.days[day] = state

    def _settle_days(self, current: str | None, state: str) -> None:
        """End a sweep: the day it was on says how, and the days it never reached were skipped."""
        with self.lock:
            if current and self.days.get(current) == "building":
                self.days[current] = state
            for day, seen in self.days.items():  # values only: no key is added here
                if seen == "queued":
                    self.days[day] = "skipped"

    def _publish(self, parts: list[dict], names: list[str], made: int, asked: int,
                 state: str, error: str | None = None,
                 failed: list[dict] | None = None) -> None:
        """Hand the page the montages finished so far and the jobs that never did."""
        with self.lock:
            self.report = {
                "clips": sum(p["clips"] for p in parts),
                "duration": round(sum(p["duration"] for p in parts), 2),
                "target": round(sum(p["target"] for p in parts), 2),
                "montages": made,
                "requested": asked,
                "parts": parts,
                "failed": list(failed or ()),
            }
            self.outputs = names
            self.output = names[0] if names else None
            self.finished = time.time()
            self.state = state
            self.error = error
            # a stop or a failure keeps the montages that did render; a stop before anything
            # rendered keeps the build that did
            saved = ({"report": self.report, "outputs": list(names), "state": state,
                      "days": dict(self.days)} if names else None)
            if saved:
                self.last = saved
        if saved:
            _write_last(saved)  # a reload -- or the restart behind it -- still shows this

    def busy(self) -> bool:
        with self.lock:
            return self.state in ("running", "stopping")

    def stop(self) -> bool:
        """Kill the running probes and encoders; a build unwinds as stopped."""
        cancel()  # also stops a library scan, which no build owns
        with self.lock:
            if self.state != "running":
                return False
            self.state = "stopping"
        return True

    def append(self, line: str, now: float | None = None) -> None:
        with self.lock:
            self.lines.append(line)
            self._track(line, time.time() if now is None else now)

    def _track(self, line: str, now: float) -> None:
        """Turn a log line into progress and an estimate for the page. Caller holds the lock."""
        marker = ROUND.search(line)
        if marker:
            self.round = (int(marker.group(1)), int(marker.group(2)))
            # the finished montage's counts are not this one's: show the new number alone
            # until its own clips land, rather than 4/4 beside a montage that has not started
            self.phase, self.done, self.total, self.eta = "", 0, 0, None
        counted, phase = SCANNED.search(line), "scanning"
        if not counted:
            counted, phase = RENDERED.search(line), "rendering"
        if not counted:
            return
        step, total = int(counted.group(1)), int(counted.group(2))
        if phase != self.phase or step <= self.done:  # a new phase, or the next montage
            self.phase, self._base = phase, (now, step)
            if phase == "scanning":  # a new job: the last job's montages are all cut
                self.round = (0, 0)
        self.done, self.total = step, total
        waited, gained = now - self._base[0], step - self._base[1]
        if step < total and waited >= 2.0 and gained >= 1:
            left = (total - step) * waited / gained
            if phase == "rendering":  # every montage re-renders, so count the ones left
                left *= max(1, self.round[1] - self.round[0] + 1)
            self.eta = left
        else:
            self.eta = None  # the scan just finished: the render's cost is not known yet

    def snapshot(self) -> dict:
        with self.lock:
            outputs = _output_urls(self.outputs)
            self.last = _present(self.last)  # a file deleted under the open page heals here
            saved = _output_urls(self.last["outputs"]) if self.last else []
            # a saved build whose files have since gone is not a result worth showing
            last_view = ({"report": self.last["report"], "outputs": saved,
                          "state": self.last["state"]} if saved else None)
            progress = None
            if self.total:
                progress = {"phase": self.phase, "done": self.done, "total": self.total,
                            "eta": None if self.eta is None else round(self.eta)}
            return {"state": self.state, "lines": self.lines[-200:], "report": self.report,
                    "error": self.error, "output": outputs[0] if outputs else None,
                    "outputs": outputs, "last": last_view, "days": dict(self.days),
                    "missing": [b for b in BINARIES if not have(b)],
                    "started": STARTED, "stale": stale_code(), "progress": progress,
                    "montage": self.round[0], "montages": self.round[1],
                    "elapsed": (round(time.time() - self.job_started)
                                if self.job_started else None),
                    "took": (round(self.finished - self.job_started)
                             if self.finished and self.job_started else None)}


JOB = Job()
JOB.restore()  # the build and the day map this server had before it restarted
SCAN = Scan()  # the dates panel's probe, reported beside the build's progress

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Montage</title>
<link rel="icon" href="data:,">
<style>
  :root {
    color-scheme: light dark;
    --fg:#1b1d22; --muted-fg:#5b6270; --bg:#f4f5f8; --panel:#fff;
    --line:#dcdfe6; --accent:#2563eb; --accent-fg:#fff; --danger:#b91c1c;
    --log-bg:#f0f2f6; --bar-bg:rgba(255,255,255,.94);
    --radius:10px; --radius-sm:6px; --control:32px;
    --fs-title:22px; --fs-section:15px; --fs-body:14px; --fs-meta:13px;
    --shadow:0 1px 2px rgba(16,24,40,.06);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --fg:#e7e9ee; --muted-fg:#99a1b0; --bg:#0f1115; --panel:#171a20;
      --line:#2b303a; --accent:#5b8cff; --accent-fg:#0b1020; --danger:#c62f2f;
      --log-bg:#0c0e12; --bar-bg:rgba(15,17,21,.94);
      --shadow:0 1px 2px rgba(0,0,0,.4);
    }
  }
  * { box-sizing:border-box; }
  body { font:var(--fs-body)/1.55 system-ui,-apple-system,sans-serif; margin:0 auto;
    padding:24px 24px 96px; max-width:1240px; background:var(--bg); color:var(--fg); }
  h1 { font-size:var(--fs-title); margin:0; letter-spacing:-.01em; }
  h2 { font-size:var(--fs-section); margin:0 0 10px; font-weight:600; }
  a { color:var(--accent); }
  .muted { color:var(--muted-fg); font-size:var(--fs-meta); }
  .badge { font-size:12px; padding:1px 7px; border-radius:999px; border:1px solid var(--line);
    background:var(--log-bg); color:var(--muted-fg); }
  #timer { font-variant-numeric: tabular-nums; }
  #bar { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  /* settings read as labelled fields, so a value never drifts from its label when wrapping */
  .fields { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr));
    gap:10px 12px; }
  .fields label { display:flex; flex-direction:column; gap:4px; font-size:var(--fs-meta);
    color:var(--muted-fg); }
  .fields input, .fields select { width:100%; }
  .fields .wide { grid-column:1 / -1; }  /* a value too long for one cell owns the row */
  /* source on the left, dates and build settings on the right; one column when narrow */
  .grid { display:grid; grid-template-columns:minmax(0,1.12fr) minmax(0,.88fr);
    gap:18px; align-items:start; margin-top:14px; }
  .col { display:flex; flex-direction:column; gap:18px; min-width:0; }
  @media (max-width:1000px) { .grid { grid-template-columns:minmax(0,1fr); } }
  input[type=text], input[type=number], select { height:var(--control); padding:0 9px;
    border:1px solid var(--line); border-radius:var(--radius-sm); font:inherit;
    background:var(--panel); color:inherit; }
  input:focus-visible, select:focus-visible, button:focus-visible, a:focus-visible {
    outline:2px solid var(--accent); outline-offset:2px; }
  button { height:var(--control); padding:0 12px; border:1px solid var(--line);
    border-radius:var(--radius-sm); background:transparent; color:inherit; font:inherit;
    cursor:pointer; transition:border-color .12s, filter .12s; }
  button:hover:not(:disabled) { border-color:var(--accent); }
  button.primary { background:var(--accent); border-color:var(--accent); color:var(--accent-fg); }
  button.primary:hover:not(:disabled) { filter:brightness(1.06); }
  button:disabled { opacity:.5; cursor:default; }
  button.on { background:var(--accent); border-color:var(--accent); color:var(--accent-fg); }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:var(--radius);
    padding:16px; box-shadow:var(--shadow); }
  .list { max-height:230px; overflow:auto; margin-top:10px; }
  .list label { display:flex; gap:8px; align-items:center; padding:3px 0; }
  .dir { cursor:pointer; color:var(--accent); padding:2px 0; }
  pre { background:var(--log-bg); padding:10px 12px; border:1px solid var(--line);
    border-radius:var(--radius-sm); max-height:220px; overflow:auto; font-size:12px;
    margin:10px 0 0; white-space:pre-wrap; }
  video { width:100%; max-height:420px; background:#000; border-radius:var(--radius-sm);
    margin-top:10px; }
  .montage { margin-top:14px; padding-top:12px; border-top:1px solid var(--line); }
  .mtitle { font-weight:600; }
  .warn { background:var(--danger); color:#fff; border-radius:var(--radius-sm);
    padding:8px 10px; margin:10px 0; font-size:var(--fs-meta); }
  #sel { max-height:190px; overflow-y:auto; }
  #sel .row { justify-content:space-between; border-bottom:1px solid var(--line); padding:2px 0; }
  .editor { margin-top:10px; }
  .cliplist { max-height:330px; overflow:auto; margin:8px 0; }
  .cliprow { display:grid; grid-template-columns:auto auto 40px minmax(0,1fr) auto auto auto;
    gap:8px; align-items:center; padding:3px 0; cursor:pointer; }
  .cliprow .exts { display:flex; gap:4px; }
  .cliprow .ext { width:66px; }
  .cliprow .play { width:26px; height:26px; padding:0; font-size:13px; line-height:1; }
  .playing { margin:8px 0; }
  .playing video { width:100%; max-height:280px; background:#000; border-radius:4px; }
  .cliprow img { width:96px; height:54px; object-fit:cover; border-radius:4px; background:#8882; }
  .cname { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  /* the month's days, with its Spread button beside them instead of below */
  .dates { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:12px;
    align-items:start; }
  #dateacts { display:flex; flex-direction:column; gap:8px; align-items:stretch; }
  @media (max-width:620px) {  /* a narrow window: the buttons above the days, never below */
    .dates { grid-template-columns:minmax(0,1fr); }
    #dateacts { order:-1; }
    body { padding-bottom:140px; }  /* the bar wraps to more than one line */
  }
  /* the run bar: actions and live status stay put while the page scrolls */
  #runbar { position:fixed; left:0; right:0; bottom:0; z-index:5;
    background:var(--bar-bg); border-top:1px solid var(--line);
    backdrop-filter:blur(8px); }
  #runbar .inner { max-width:1240px; margin:0 auto; padding:10px 24px;
    display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  #runbar .grow { flex:1 1 0; min-width:0; overflow:hidden; text-overflow:ellipsis;
    white-space:nowrap; }
  #result { margin-top:18px; }
  /* a day's own state during a sweep, spelled beside it and coloured at the two ends */
  .dstate:empty { display:none; }
  .dstate[data-state=done] { color:var(--accent); }
  .dstate[data-state=failed] { color:var(--danger); }
</style></head><body>
<div class="row" style="justify-content:space-between;align-items:baseline">
  <h1 style="margin:0">Montage</h1>
  <a href="/classic" class="muted" title="the page as it was before the redesign">classic UI</a>
</div>
<div id="stale" class="warn" style="display:none"></div>
<div class="muted" style="margin-top:4px">Pick one or more folders, tick the videos, build. Only video files are listed.</div>

<div class="grid">
<div class="col">
<div class="panel">
  <h2>Source</h2>
  <div class="row">
    <input id="path" type="text" style="flex:1;min-width:240px" placeholder="folder path">
    <button onclick="up()">Up</button>
    <button onclick="scan()">Scan</button>
  </div>
  <div class="row" style="margin-top:8px">
    <button onclick="browse()">Choose videos&hellip;</button>
    <button onclick="chooseFolder()">Choose folder&hellip;</button>
    <button onclick="selectFolder()">Select entire folder</button>
    <label class="muted"><input id="deep" type="checkbox" checked onchange="scan()"> include subfolders</label>
    <span id="scaninfo" class="muted"></span>
  </div>
  <div class="row" style="margin-top:8px">
    <span class="muted">orientation</span>
    <button id="oany" class="on" onclick="setOrient('any')">any</button>
    <button id="ov" onclick="setOrient('vertical')">vertical</button>
    <button id="oh" onclick="setOrient('horizontal')">horizontal</button>
    <span id="orientationinfo" class="muted"></span>
  </div>
  <div id="dirs" class="list"></div>
  <div id="filelist" class="list"></div>
  <div class="row" style="margin-top:10px">
    <button onclick="addAll()">Add all shown</button>
    <button onclick="clearSel()">Clear</button>
    <span id="selinfo" class="muted"></span>
  </div>
  <div id="sel" class="list"></div>
</div>
</div>

<div class="col">
<div class="panel">
  <h2>Dates</h2>
  <div class="row">
    <input id="libroot" type="text" style="flex:1;min-width:200px" placeholder="folders to scan for dates (semicolon separated)">
    <button onclick="scanLibrary()">Scan library</button>
  </div>
  <div class="muted" style="margin-top:6px">Click a month to tick it: the days below are the ticked months' days together. Spread draws on every file they hold, and a day marked day-ready can be cut on its own.</div>
  <div id="months" class="list"></div>
  <div class="dates">
    <div id="days" class="list"></div>
    <div id="dateacts">
      <button id="spread" class="primary" hidden onclick="buildDate('month')">Spread across month</button>
      <button id="alldays" hidden onclick="buildDate('days')" title="one day montage for every day-ready day of the ticked months">Build all ready days</button>
      <span id="poolinfo" class="muted"></span>
    </div>
  </div>
  <div class="fields" style="margin-top:12px">
    <label>clips/day<input id="maxclips" type="number" value="10" min="1" max="40"></label>
    <label>videos/montage<input id="videos" type="number" value="" min="5" placeholder="all" title="blank: every file the ticked months hold; 5 or more narrows the pool"></label>
    <span id="vhint" class="muted"></span>
  </div>
  <div class="row" style="margin-top:10px">
    <label class="muted"><input id="split" type="checkbox"> split vertical / horizontal</label>
    <span id="planinfo" class="muted"></span>
    <span id="cachebadge" class="badge" hidden title="the metadata cache answered the whole scan, so no file was probed">dates cached</span>
  </div>
</div>

<div class="panel">
  <h2>Build</h2>
  <div class="fields">
    <label>seconds<input id="target" type="number" value="45" min="2" step="1"></label>
    <label>per file<input id="persource" type="number" value="2" min="1" max="10"></label>
    <label>clip min<input id="mindur" type="number" value="2" min="0.5" step="0.5"></label>
    <label>clip max<input id="maxdur" type="number" value="8" min="1" step="0.5"></label>
    <label>montages<input id="montages" type="number" value="2" min="1" max="6"></label>
    <label class="wide">output<select id="orient">
      <option value="1920x1080:pad">landscape 16:9</option>
      <option value="1080x1920:fill">vertical 9:16</option>
      <option value="1080x1080:fill">square 1:1</option>
    </select></label>
  </div>
  <div class="row" style="margin-top:10px">
    <label class="muted" title="Whisper word timestamps: speech density in the score, and cuts snap to words (slow the first time, then cached per clip)"><input id="asr" type="checkbox"> speech</label>
    <label class="muted" title="laughter and applause from the audio track (slow the first time, then cached per clip)"><input id="laugh" type="checkbox"> laughter</label>
  </div>
  <div class="row" style="margin-top:8px">
    <input id="music" type="text" style="flex:1;min-width:260px" placeholder="music file (optional)">
  </div>
  <pre id="log"></pre>
</div>
</div>
</div>

<div class="panel" id="result" style="display:none">
  <strong id="rsummary"></strong>
  <div id="rnote" class="muted"></div>
  <div id="players"></div>
</div>

<div id="runbar"><div class="inner">
  <button id="run" class="primary" onclick="start()">Build montage</button>
  <button id="random" onclick="randomBuild()" title="10 random videos that already have signals scanned: 6 seconds from each, 60 seconds in all">Random montage</button>
  <button id="stop" onclick="stopBuild()" disabled title="stop the probe or the build">Stop</button>
  <span id="picks" class="muted"></span>
  <span id="state" class="muted" role="status" aria-live="polite">ready</span>
  <span id="timer" class="muted"></span>
  <span id="bar" class="muted grow"></span>
</div></div>

<script>
const $ = (id) => document.getElementById(id);
const sel = new Map();  // path -> { rel, size }: the ticked files and how big each one is
let cur = { path: "", parent: "", dirs: [], videos: [], deep: true };
let orient = "any";
let lib = { picked: [], months: [], days: [], total: 0 };
const mb = (n) => (n / 1048576).toFixed(1) + " MB";
const human = (n) => (n >= 1073741824 ? (n / 1073741824).toFixed(1) + " GB" : mb(n));
const setState = (t) => { $("state").textContent = t; };
let working = false;  // a build or a probe owns the pipeline: nothing else may start
let readyDays = 0;    // day-ready days in the ticked months
let poolFiles = 0;    // files those months hold: the spread's only real cap
let dayStates = {};   // day -> the sweep's state for it, from the last status poll

// The ticked months the scan actually found: a tick outlives a folder that is gone.
const tickedHere = () => (lib.picked || []).filter(
  (month) => (lib.months || []).some((m) => m.month === month));

// The spread's floor, mirrored from the server (pick.MIN_MONTH_VIDEOS): a blank box means
// every file the months hold, so only a number can be too small.
const VIDEOS_MIN = 5;
function videosState() {
  const raw = $("videos").value.trim();
  if (!raw) return { blank: true, bad: false, n: 0 };
  const n = Number(raw);
  return { blank: false, bad: !Number.isFinite(n) || n < VIDEOS_MIN, n: n };
}

// Every control that starts work goes off together, so a second build can never start
// behind the first; each keeps its own reason to be off when nothing is running.
function syncActions() {
  $("run").disabled = working || $("run").dataset.blocked === "1";
  $("random").disabled = working;
  $("spread").disabled = working || !tickedHere().length || videosState().bad
    || poolFiles < VIDEOS_MIN;
  $("alldays").disabled = working || !readyDays;
  document.querySelectorAll(".daybtn").forEach((btn) => { btn.disabled = working; });
}
// m:ss (or h:mm:ss), for the run timer and the estimate beside it
const clock = (seconds) => {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return (h ? h + ":" + mm : mm) + ":" + String(sec).padStart(2, "0");
};

// The bar the CLI draws on a terminal, from the counts the status already carries.
function barText(p) {
  const width = 24, total = p.total || 0;
  if (!total) return "";
  const done = Math.max(0, Math.min(p.done || 0, total));
  const filled = Math.round(width * done / total);
  return "[" + "#".repeat(filled) + "-".repeat(width - filled) + "] " + done + "/" +
    total + " (" + Math.floor(100 * done / total) + "%)";
}

// The ASCII bar is for the eye; a screen reader gets the same counts as a progress bar.
// aria-valuemin is left unset, since zero is a progressbar's default.
function setBarAria(p) {
  const el = $("bar");
  const keys = ["role", "aria-valuemax", "aria-valuenow", "aria-label"];
  if (!p || !p.total) { keys.forEach((k) => el.removeAttribute(k)); return; }
  const done = Math.max(0, Math.min(p.done || 0, p.total));
  el.setAttribute("role", "progressbar");
  el.setAttribute("aria-valuemax", String(p.total));
  el.setAttribute("aria-valuenow", String(done));
  el.setAttribute("aria-label", (p.phase || "progress") + " " + done + " of " + p.total);
}

// "0:42 \u00b7 montage 2 of 3 \u00b7 rendering 3/8 \u00b7 ~4:10 left": the status carries the
// elapsed seconds, so this is formatting only; the estimate appears once the pipeline has
// a rate, and belongs beside the montage it counts the rest of.
function timerText(data) {
  const bits = [];
  if (data.elapsed != null) bits.push(clock(data.elapsed));
  const p = data.progress;
  if (data.montage) bits.push("montage " + data.montage + " of " + data.montages);
  if (p) bits.push(p.phase + " " + p.done + "/" + p.total);
  if (p && p.eta) bits.push("~" + clock(p.eta) + " left");
  return bits.join(" \u00b7 ");
}

async function scan(target) {
  const path = target ?? $("path").value;
  const deep = $("deep").checked ? "1" : "0";
  const res = await fetch("/api/list?path=" + encodeURIComponent(path) + "&deep=" + deep + "&orientation=" + encodeURIComponent(orient));
  const data = await res.json();
  if (!res.ok) { $("scaninfo").textContent = data.error || "scan failed"; return; }
  cur = data;
  $("path").value = data.path;
  saveInputs();
  $("scaninfo").textContent = data.videos.length + " video file(s)";
  $("orientationinfo").textContent = data.counts ? data.counts.vertical + " vertical | " + data.counts.horizontal + " horizontal | " + data.counts.unknown + " unknown" : "";
  const dirsEl = $("dirs");
  dirsEl.textContent = "";
  if (!data.dirs.length) {
    const none = document.createElement("div");
    none.className = "muted"; none.textContent = "no subfolders";
    dirsEl.append(none);
  }
  data.dirs.slice(0, 500).forEach((name) => {
    const d = document.createElement("div");
    d.className = "dir";
    d.textContent = "\\u{1F4C1} " + name;
    d.onclick = () => scan(data.path + "/" + name);
    dirsEl.append(d);
  });
  renderVideos();
}

function renderVideos() {
  const el = $("filelist");
  el.textContent = "";
  if (!cur.videos.length) {
    const none = document.createElement("div");
    none.className = "muted"; none.textContent = "no video files here";
    el.append(none); return;
  }
  cur.videos.forEach((v) => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = sel.has(v.path);
    box.onchange = () => {
      if (box.checked) sel.set(v.path, { rel: v.rel, size: v.size }); else sel.delete(v.path);
      renderSel();
    };
    const name = document.createElement("span");
    name.textContent = cur.deep ? v.rel : v.name;
    const size = document.createElement("span");
    size.className = "muted";
    size.textContent = mb(v.size) + (v.excluded ? " (" + v.excluded + ")" : "");
    label.append(box, name, size);
    el.append(label);
  });
}

function renderSel() {
  const el = $("sel");
  el.textContent = "";
  $("selinfo").textContent = sel.size ? sel.size + " selected" : "nothing selected yet";
  sel.forEach((file, path) => {
    const row = document.createElement("div");
    row.className = "row";
    const name = document.createElement("span");
    name.textContent = file.rel; name.title = path;
    const x = document.createElement("button");
    x.textContent = "\\u2715"; x.title = "remove";
    x.onclick = () => { sel.delete(path); renderSel(); renderVideos(); };
    row.append(name, x);
    el.append(row);
  });
  renderPicks();
}

// What Build montage will spend, beside the button that spends it. A file only carries a
// size when a listing showed one, so the total appears only when every picked file has it.
function renderPicks() {
  const el = $("picks"), n = sel.size;
  if (!n) { el.textContent = "no videos picked"; return; }
  const sizes = [...sel.values()].map((file) => file.size);
  const total = sizes.every(Number.isFinite) ? " · " + human(sizes.reduce((a, b) => a + b, 0)) : "";
  el.textContent = n + " video" + (n === 1 ? "" : "s") + total;
}

function addAll() {
  cur.videos.forEach((v) => { if (!v.excluded) sel.set(v.path, { rel: v.rel, size: v.size }); });
  renderSel(); renderVideos();
}
function clearSel() { sel.clear(); renderSel(); renderVideos(); }
function up() { if (cur.parent) scan(cur.parent); }

async function browse() {
  setState("opening dialog\u2026");
  try {
    const res = await fetch("/api/browse");
    const data = await res.json();
    if (!res.ok) { setState("error: " + data.error); return; }
    data.paths.forEach((p) => sel.set(p, { rel: p.split(/[\\/]/).pop(), size: null }));
    renderSel(); renderVideos();
    setState("ready");
  } catch (err) { setState("error: " + err.message); }
}

// One POST that returns the server's JSON or throws a message worth showing.
async function post(url, payload) {
  const res = await fetch(url, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "HTTP " + res.status);
  return data;
}

// Start one build and keep the pane polling it; a refused request says why.
async function runBuild(payload) {
  working = true;  // until a poll says otherwise, this build owns the pipeline
  syncActions();
  setState("starting\\u2026");
  try {
    await post("/api/run", payload);
  } catch (err) {
    working = false;
    syncActions();
    setState("error: " + err.message);
    return;
  }
  poll();
}

// The output size every Build button asks for: the orientation box decides it.
function outputSize() {
  const [size, fit] = $("orient").value.split(":");
  const [width, height] = size.split("x").map(Number);
  return { width, height, fit };
}

async function start() {
  if (!sel.size) { setState("select at least one video first"); return; }
  const payload = {
    sources: [...sel.keys()],
    target: Number($("target").value), per_source: Number($("persource").value),
    min_dur: Number($("mindur").value), max_dur: Number($("maxdur").value),
    ...outputSize(), music: $("music").value.trim(),
    montages: Number($("montages").value), asr: $("asr").checked, laugh: $("laugh").checked,
  };
  runBuild(payload);
}

async function stopBuild() {
  $("stop").disabled = true;
  setState("stopping...");
  try { await fetch("/api/stop", { method: "POST" }); }
  catch (err) { setState("error: " + err.message); }
}

// Warn when the code on disk is newer than the code this server imported at startup.
function showStale(data) {
  const box = $("stale");
  const changed = data.stale || [];
  if (!changed.length) { box.style.display = "none"; return; }
  const since = data.started ? new Date(data.started * 1000).toLocaleTimeString() : "startup";
  box.style.display = "";
  box.textContent = "Running older code: " + changed.join(", ") + " changed after this server " +
    "started (" + since + "), so builds still use the old pipeline. Stop it with Ctrl+C and run " +
    "python -m montage gui again.";
}

let timer = null;
async function poll() {
  clearTimeout(timer);
  try {  // a dropped status call must never freeze the pane: keep the log, retry
    renderStatus(await (await fetch("/api/status")).json());
  } catch (err) {
    setState("output window not updating (" + err.message + "), retrying...");
    timer = setTimeout(poll, 1500);
  }
}

let shown = "";  // the outputs already drawn, so a poll never reloads a playing video

// One finished build's summary and players: this session's run, or the build a reload
// restored from the record the server saved beside its cache.
function showResult(data, prefix) {
  const r = data.report || {};
  const parts = r.parts || [];
  const made = r.montages || 1, asked = r.requested || made;
  $("result").style.display = "";
  $("rsummary").textContent = prefix + (asked > made
    ? made + " of " + asked + " montages (footage used up)"
    : made + " montage" + (made > 1 ? "s" : "")) +
    " \u00b7 " + (r.clips || 0) + " clips \u00b7 " + (r.duration || 0) + "s of video" +
    (data.state === "done" ? "" : " \u00b7 stopped early");
  $("rnote").textContent = (r.failed || [])
    .map((job) => job.label + ": " + job.error).join(" \u00b7 ");  // named by the server
  const key = (data.outputs || []).join("|");
  if (key === shown) return;  // already on screen: rebuilding the cards would restart it
  shown = key;
  const box = $("players");
  box.textContent = "";
  (data.outputs || []).forEach((url, i) => {
    const part = parts[i] || {};
    const name = decodeURIComponent(url.split("/").pop().split("?")[0]);
    const card = document.createElement("div");
    card.className = "montage";
    const head = document.createElement("div");
    head.className = "mtitle";
    head.textContent = "montage " + (part.montage || i + 1) +
      (part.of > 1 ? " of " + part.of : "") + " \u00b7 " + name;
    const meta = document.createElement("div");
    meta.className = "muted";
    meta.textContent = [(part.clips ? part.clips + " clip" + (part.clips > 1 ? "s" : "") : ""),
      (part.duration ? part.duration.toFixed(1) + "s" : ""), (part.label || "")]
      .filter(Boolean).join(" \u00b7 ");
    const v = document.createElement("video");
    v.controls = true; v.preload = "metadata"; v.src = url;
    const a = document.createElement("a");
    a.href = url; a.download = ""; a.textContent = "download " + name;
    card.append(head, meta, v, a);
    const edit = document.createElement("button");
    edit.textContent = "Edit clips\u2026";
    edit.title = "drop clips that do not fit and render a new file";
    edit.style.marginTop = "8px";
    edit.onclick = () => toggleEditor(part.edl || "", card);
    card.append(edit);
    box.append(card);
  });
}

// Nothing to show: the panel goes away and the next build draws its cards afresh.
function hideResult() {
  $("result").style.display = "none";
  shown = "";
}

function renderStatus(data) {
  showStale(data);
  $("log").textContent = data.lines.join("\\n");
  $("log").scrollTop = $("log").scrollHeight;
  const running = data.state === "running";
  working = running || data.state === "stopping";
  $("stop").disabled = !running;
  syncActions();
  dayStates = data.days || {};  // a sweep says where each day it owns stands
  paintDays();
  // one expression, so a finished build's "took" is never left beside a running state
  $("timer").textContent = working ? timerText(data)
    : (data.took ? "took " + clock(data.took) : "");
  $("bar").textContent = working && data.progress ? barText(data.progress) : "";
  setBarAria(working ? data.progress : null);
  if (working) {
    setState(data.state === "stopping" ? "stopping\u2026" : "working\u2026");
    timer = setTimeout(poll, 800);
    return;
  }
  if (data.state === "error" || data.state === "done" || data.state === "stopped") {
    setState(data.state === "error" ? "error: " + data.error : data.state);
    if (!data.output) { hideResult(); return; }  // it rendered nothing to keep
    showResult(data, "");
    return;
  }
  // nothing running and nothing finished in this session: the build the server remembers
  if (data.last) { setState("ready"); showResult(data.last, "last build \u00b7 "); return; }
  hideResult();
  setState("ready");
}

// A finished montage's clips: tick what does not fit, rebuild as a new file.
async function toggleEditor(edl, card) {
  const open = card.querySelector(".editor");
  if (open) { open.hidden = !open.hidden; return; }
  if (!edl) { setState("this montage has no timeline to edit"); return; }
  const box = document.createElement("div");
  box.className = "editor";
  box.textContent = "loading clips\u2026";
  card.append(box);
  let data;
  try {
    const res = await fetch("/api/clips?edl=" + encodeURIComponent(edl));
    data = await res.json();
    if (!res.ok) throw new Error(data.error || "HTTP " + res.status);
  } catch (err) {
    box.textContent = "could not read the timeline: " + err.message;
    return;
  }
  box.textContent = "";
  const head = document.createElement("div");
  head.className = "muted";
  head.textContent = "Tick the clips that do not fit, and add seconds to the ones cut " +
    "short, then rebuild. A negative number takes seconds back and frees them for the cut " +
    "beside it: the rows show what each cut will be. The new montage is written as a new file; " +
    "the original stays.";
  const list = document.createElement("div");
  list.className = "cliplist";
  const foot = document.createElement("div");
  foot.className = "row";
  const count = document.createElement("span");
  count.className = "muted";
  const rebuild = document.createElement("button");
  rebuild.className = "primary";
  rebuild.textContent = "Rebuild as a new version";
  const drops = new Set();   // clip ids ticked away
  const longer = new Map();  // clip id -> seconds asked for at each end, never both zero
  const paints = [];         // every row's length line, so a tick repaints its neighbours too
  const MIN_KEEP = 1.0;  // what a cut keeps of itself when it gives room back
  // What every row will render as: the asks applied in the order the rebuild applies them, a cut
  // that gives room back moving first so the cut that grows into that room sees it. The same rule
  // as the server's _limits and _window, so a figure is what it will render.
  let planned = null;  // the windows, until an ask or a tick changes them
  const plan = () => {
    if (planned) return planned;
    const kept = data.clips.filter((clip) => !drops.has(clip.id));
    const win = new Map(kept.map((clip) => [clip, { start: clip.in, end: clip.out }]));
    const room = (clip) => {  // the file's own ends, and the kept cuts of it either side
      let low = 0, high = clip.span;
      kept.forEach((other) => {
        if (other === clip || other.src !== clip.src) return;
        const edge = win.get(other);
        if (edge.end <= clip.in + 1e-6) low = Math.max(low, edge.end);
        else if (edge.start >= clip.out - 1e-6) high = Math.min(high, edge.start);
      });
      return { start: Math.max(0, clip.in - low), end: Math.max(0, high - clip.out) };
    };
    const move = (clip) => {  // that cut's ends, out into its room or back into itself
      const asked = longer.get(clip.id), was = win.get(clip), space = room(clip);
      if (!asked) return;
      const keep = Math.min(MIN_KEEP, clip.dur);  // a cut shorter than that keeps itself
      was.start = asked.start >= 0 ? clip.in - Math.min(asked.start, space.start)
                                   : Math.min(clip.in - asked.start, clip.out - keep);
      was.end = asked.end >= 0 ? clip.out + Math.min(asked.end, space.end)
                               : Math.max(clip.out + asked.end, was.start + keep);
    };
    const gives = (clip) => { const asked = longer.get(clip.id);
                              return asked && (asked.start < 0 || asked.end < 0); };
    kept.filter(gives).forEach(move);
    kept.forEach(move);
    planned = win;
    return win;
  };
  const say = (clip, when) => {  // the length the rebuild will reach, not just what was asked
    const win = plan().get(clip), reach = win ? win.end - win.start : clip.dur;
    when.textContent = clock(clip.in) + " \u00b7 " + clip.dur.toFixed(1) + "s" +
      (Math.abs(reach - clip.dur) > 1e-6 ? " \u2192 " + reach.toFixed(1) + "s" : "");
  };
  const playing = document.createElement("div");  // the asked seconds, from the source file
  playing.className = "playing"; playing.hidden = true;
  const caption = document.createElement("div");
  caption.className = "muted";
  const player = document.createElement("video");
  player.controls = true; player.preload = "metadata"; player.playsInline = true;
  let stop = 0;  // where the rebuilt clip ends, so the preview never runs on past it
  player.ontimeupdate = () => { if (player.currentTime >= stop) player.pause(); };
  player.onerror = () => {
    caption.textContent = "this file will not play in the browser; the rebuild can still cut it";
  };
  const play = (clip) => {
    const win = plan().get(clip) || { start: clip.in, end: clip.out };
    const { start, end } = win;
    const url = "/source/" + encodeURIComponent(data.edl) + "/" + clip.id;
    caption.textContent = "playing #" + clip.index + " \u00b7 " + clock(start) + "\u2013" +
      clock(end) + " of " + clip.name + ": the seconds the rebuild will keep";
    playing.hidden = false;
    stop = end;
    const jump = () => { player.currentTime = start; player.play(); };
    if (player.dataset.url === url && player.readyState >= 1) return jump();
    player.dataset.url = url;  // one player: a second row only costs the seek
    player.src = url;
    player.onloadedmetadata = jump;
  };
  playing.append(caption, player);
  const sync = () => {
    planned = null;  // the asks or the ticks changed what the rows will render
    const said = [];
    if (drops.size) said.push(drops.size + " to drop");
    if (longer.size) said.push(longer.size + " to move");
    count.textContent = said.length ? said.join(" \u00b7 ") : "nothing changed yet";
    rebuild.disabled = !said.length;
    paints.forEach((paint) => paint());
  };
  data.clips.forEach((clip) => {
    const row = document.createElement("label");
    row.className = "cliprow";
    const tick = document.createElement("input");
    tick.type = "checkbox";
    tick.onchange = () => {
      if (tick.checked) drops.add(clip.id); else drops.delete(clip.id);
      sync();
    };
    const img = document.createElement("img");
    img.src = clip.thumb; img.alt = ""; img.loading = "lazy";
    const pos = document.createElement("span");
    pos.textContent = "#" + clip.index;
    const nm = document.createElement("span");
    nm.className = "cname"; nm.textContent = clip.name; nm.title = clip.name;
    const when = document.createElement("span");
    when.className = "muted";
    const exts = document.createElement("span");
    exts.className = "exts";
    const changed = () => {
      const asked = { start: Number(exts.children[0].value) || 0,
                      end: Number(exts.children[1].value) || 0 };
      if (asked.start || asked.end) longer.set(clip.id, asked); else longer.delete(clip.id);
      sync();
    };
    const box = (side, hint) => {  // one box per end: the head and the tail are not alike
      const el = document.createElement("input");
      el.type = "number"; el.className = "ext"; el.dataset.side = side;
      el.step = "0.5"; el.value = "0"; el.min = "-30"; el.max = "30";
      el.title = hint;
      el.onclick = (event) => event.stopPropagation();  // the row's tick was not clicked
      el.oninput = changed;
      return el;
    };
    const limit = "as far as the file and the cuts beside it allow";
    exts.append(box("start", "seconds to add before this cut (negative gives some back), " + limit),
                box("end", "seconds to add after this cut (negative gives some back), " + limit));
    const hear = document.createElement("button");  // the seconds on offer, before committing
    hear.type = "button"; hear.className = "play"; hear.textContent = "\u25b8";
    const hint = "play the seconds this cut will keep, from the source file";
    hear.title = hint;
    hear.onclick = (event) => { event.preventDefault(); play(clip); };
    paints.push(() => {
      say(clip, when);
      hear.disabled = drops.has(clip.id);  // a ticked cut keeps nothing to hear
      hear.title = hear.disabled ? "this cut is ticked to drop" : hint;
    });
    row.append(tick, img, pos, nm, when, exts, hear);
    list.append(row);
  });
  rebuild.onclick = async () => {
    rebuild.disabled = true;
    setState("starting the new cut\u2026");
    try {
      await post("/api/trim", { edl: data.edl, drop: [...drops],
                                extend: Object.fromEntries(longer) });
      working = true;
      syncActions();
      poll();
    } catch (err) {
      setState("error: " + err.message);
      rebuild.disabled = false;
    }
  };
  sync();
  foot.append(count, rebuild);
  box.append(head, list, playing, foot);
}

async function checkEnv() {
  const data = await (await fetch("/api/status")).json();
  showStale(data);
  if (data.missing && data.missing.length) {
    $("run").dataset.blocked = "1";
    syncActions();
    setState("cannot build: " + data.missing.join(" + ") + " not on PATH");
  }
}

function applyOrient(value) {
  orient = value;
  $("oany").classList.toggle("on", value === "any");
  $("ov").classList.toggle("on", value === "vertical");
  $("oh").classList.toggle("on", value === "horizontal");
}

function setOrient(value) {
  applyOrient(value);
  if (value === "vertical") $("orient").value = "1080x1920:fill";
  if (value === "horizontal") $("orient").value = "1920x1080:pad";
  saveInputs();
  scan();
}

// The settings survive a refresh: every field is written back to localStorage.
const SAVED = "montage.inputs";
const MONTH_KEY = "montage.month";  // the months ticked in the dates panel, for a reload
const FIELDS = ["path", "libroot", "deep", "maxclips", "videos", "split",
                "target", "persource", "mindur", "maxdur", "montages", "asr", "laugh",
                "orient", "music"];

function saveInputs() {
  const out = { orientation: orient };  // not "orient": that id is the size preset
  FIELDS.forEach((id) => {
    const el = $(id);
    if (el) out[id] = el.type === "checkbox" ? el.checked : el.value;
  });
  try { localStorage.setItem(SAVED, JSON.stringify(out)); } catch (err) { /* no storage */ }
}

function loadInputs() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(SAVED) || "null"); } catch (err) { saved = null; }
  if (!saved) return;
  FIELDS.forEach((id) => {
    const el = $(id);
    if (!el || !(id in saved)) return;
    if (el.type === "checkbox") el.checked = !!saved[id]; else el.value = saved[id];
  });
  if (saved.orientation) applyOrient(saved.orientation);
}

async function pickFolders() {
  setState("opening folder dialog...");
  try {
    const res = await fetch("/api/browse-folder");
    const data = await res.json();
    if (!res.ok) { setState("error: " + data.error); return []; }
    setState("ready");
    return data.paths || [];
  } catch (err) { setState("error: " + err.message); return []; }
}

async function chooseFolder() {
  const chosen = await pickFolders();
  if (!chosen.length) return;
  $("path").value = chosen[0];
  $("libroot").value = chosen.join("; ");
  await scan(chosen[0]);
  saveInputs();
}

// Every folder picked in the dialog is listed and its videos are all ticked at once.
async function selectFolder() {
  const chosen = await pickFolders();
  if (!chosen.length) return;
  $("path").value = chosen[0];
  $("libroot").value = chosen.join("; ");
  let added = 0;
  for (const folder of chosen) {
    const res = await fetch("/api/list?path=" + encodeURIComponent(folder) +
      "&deep=1&orientation=" + encodeURIComponent(orient));
    const data = await res.json();
    if (!res.ok) { $("scaninfo").textContent = data.error || "scan failed"; continue; }
    if (folder === chosen[0]) { cur = data; renderVideos(); }
    data.videos.forEach((v) => { if (!v.excluded) { sel.set(v.path, { rel: v.rel, size: v.size }); added++; } });
  }
  renderSel();
  $("scaninfo").textContent = added + " video file(s) from " + chosen.length +
    " folder(s), " + sel.size + " selected";
  saveInputs();
}

// The months ticked in the list are scanned together: their days come back as one list.
async function scanLibrary(months) {
  const root = $("libroot").value.trim() || $("path").value.trim();
  if (!root) { $("planinfo").textContent = "type a folder to scan"; return; }
  const wanted = months || [];
  const label = wanted.join(" + ");
  $("planinfo").textContent = "scanning" + (label ? " " + label : "") + "... the first scan probes every file";
  const url = "/api/library?path=" + encodeURIComponent(root) +
    "&orientation=" + encodeURIComponent(orient) +
    (wanted.length ? "&months=" + encodeURIComponent(wanted.join(",")) : "");
  $("stop").disabled = false;
  // Probing is the slow half and the reply only lands when it is done, so the bar is fed by
  // the status polled beside the request; a build's own poll keeps the bar while it runs.
  const watch = setInterval(async () => {
    let data;
    try { data = await (await fetch("/api/status")).json(); } catch (err) { return; }
    if (data.state === "running" || data.state === "stopping") return;
    $("timer").textContent = "";
    $("bar").textContent = data.scan ? "scanning " + barText(data.scan) : "";
    setBarAria(data.scan);
  }, 500);
  try {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) { $("planinfo").textContent = data.error || "scan failed"; return; }
    lib = data;
    try { localStorage.setItem(MONTH_KEY, (lib.picked || []).join(",")); } catch (err) { /* no storage */ }
    $("cachebadge").hidden = !(data.total && !data.probed);  // nothing probed: the cache answered
    renderMonths();
    renderDays();
    const src = Object.entries(data.date_sources || {}).map(([k, v]) => k + " " + v).join(", ");
    $("planinfo").textContent = data.total + " video(s) in " + data.months.length +
      " month(s)" + (src ? " | dates from " + src : "");
  } finally {
    clearInterval(watch);
    $("stop").disabled = true;
    poll();  // the bar and timer go back to what the pipeline is (not) doing
  }
}

// A tick outlives the footage it was made for -- the folder removed, or on a drive that is
// not plugged in -- so a ticked month the scan did not find keeps its row and says so,
// rather than naming a month no row admits to and leaving the days list to explain it.
function renderMonths() {
  const el = $("months");
  el.textContent = "";
  const picked = lib.picked || [];
  const held = lib.months || [];
  const rows = held.map((m) => ({ ...m, here: true })).concat(
    picked.filter((month) => !held.some((m) => m.month === month))
      .map((month) => ({ month, here: false })));
  rows.sort((a, b) => (a.month < b.month ? -1 : 1));
  if (!rows.length) {
    const none = document.createElement("div");
    none.className = "muted"; none.textContent = "no videos found";
    el.append(none); return;
  }
  rows.forEach((m) => {
    const row = document.createElement("div");
    row.className = "dir";
    const on = picked.includes(m.month);
    row.textContent = (on ? "[x] " : "[ ] ") + m.month + (m.here
      ? " - " + m.total + " videos, " + m.days + " days, " +
        m.vertical + "V/" + m.horizontal + "H"
      : " - no footage in this scan");
    row.title = m.here
      ? (on ? "ticked: click to leave this month out" : "click to add this month")
      : "ticked, but nothing here is from this month: click to leave it out";
    row.onclick = () => toggleMonth(m.month);
    el.append(row);
  });
}

// Ticking a month adds its days to the list below, so a spread or a ready-day sweep can
// span several months. The last tick stays: a scan needs a month, and dropping it would
// only scan the newest one and tick that.
function toggleMonth(month) {
  const now = lib.picked || [];
  const next = now.includes(month) ? now.filter((m) => m !== month) : [...now, month].sort();
  if (!next.length) return;
  scanLibrary(next);
}

// The cap a spread actually has, besides its button: how many files the ticked months hold,
// and what the box will narrow that to. A too-small number is explained here, not by a build.
function renderPool() {
  const here = tickedHere();
  poolFiles = (lib.days || []).reduce((sum, d) => sum + (d.total || 0), 0);
  const state = videosState();
  const thin = here.length > 0 && poolFiles < VIDEOS_MIN;  // server refuses these too
  const bits = [];
  if (here.length) bits.push(poolFiles + " file(s) in the ticked months");
  if (here.length && !thin && !state.blank && !state.bad) {
    bits.push(state.n < poolFiles ? "spread draws " + state.n
                                  : "spread draws all of them");
  }
  $("poolinfo").textContent = bits.join(" - ");
  $("vhint").textContent = thin
    ? "a spread needs " + VIDEOS_MIN + " videos; these months hold " + poolFiles
    : (state.bad ? "videos/montage: blank for every file, or " + VIDEOS_MIN + " or more" : "");
  syncActions();
}

// Each day row wears the state its own sweep reached: queued, building, done, failed,
// stopped or skipped. The status poll carries the map; the rows only paint it.
function paintDays() {
  document.querySelectorAll(".dayrow").forEach((row) => {
    const state = dayStates[row.getAttribute("data-day")] || "";
    const el = row.querySelector(".dstate");
    el.textContent = state;
    el.dataset.state = state;
  });
}

function renderDays() {
  const el = $("days");
  el.textContent = "";
  const here = tickedHere();  // only the ticked months the scan found have days to show
  $("spread").hidden = !here.length;  // nothing with footage, nothing to spread
  $("alldays").hidden = !here.length;
  if (!here.length) { renderPool(); return; }
  const label = here.join(" + ");
  $("spread").textContent = "Spread across " +
    (here.length > 1 ? here.length + " months" : label);
  // the server marks which days are day-ready, so the page never holds the rule
  readyDays = (lib.days || []).filter((d) => d.ready).length;
  $("alldays").textContent = readyDays
    ? "Build " + readyDays + " ready day" + (readyDays === 1 ? "" : "s") : "No ready days";
  const head = document.createElement("div");
  head.className = "muted";
  head.textContent = label + " - " + lib.days.length + " day(s) with footage";
  el.append(head);
  renderPool();
  lib.days.forEach((d) => {
    const row = document.createElement("div");
    row.className = "row dayrow";
    row.setAttribute("data-day", d.day);
    const text = document.createElement("span");
    text.className = "muted";
    text.textContent = d.day + " - " + d.total + " video(s), " + d.vertical + "V/" + d.horizontal +
      "H, " + d.minutes + " min" + (d.ready ? " - day-ready" : "");
    const btn = document.createElement("button");
    btn.className = "daybtn";
    btn.textContent = "Day montage";
    btn.onclick = () => buildDate("day", d.day);
    const when = document.createElement("span");
    when.className = "muted dstate";
    row.append(btn, text, when);
    el.append(row);
  });
  paintDays();
  syncActions();
}

async function buildDate(mode, day) {
  if (mode === "month" && (videosState().bad || poolFiles < VIDEOS_MIN)) {
    renderPool();  // the hint says why, and no build is sent
    return;
  }
  const payload = {
    mode, roots: [$("libroot").value.trim() || $("path").value.trim()],
    date: day || null, months: lib.picked || [],
    orientation: orient, split: $("split").checked,
    videos: $("videos").value.trim() === "" ? null : Number($("videos").value),
    max_clips: Number($("maxclips").value),
    ...outputSize(), per_source: Number($("persource").value),
    target: Number($("target").value) || null,
    music: $("music").value.trim(),
    montages: Number($("montages").value), asr: $("asr").checked, laugh: $("laugh").checked,
  };
  runBuild(payload);
}

// Ten random files with scanned signals, six seconds each: one press, one new cut.
async function randomBuild() {
  runBuild({ mode: "random", roots: [$("libroot").value.trim() || $("path").value.trim()],
    ...outputSize(), music: $("music").value.trim() });
}

$("videos").addEventListener("input", () => { renderPool(); syncActions(); });
document.addEventListener("input", saveInputs);
document.addEventListener("change", saveInputs);
window.addEventListener("focus", checkEnv);  // re-check stale code when you come back
loadInputs();
renderSel();
checkEnv();
scan($("path").value || "");
poll();
// The months the dates panel had ticked come back with their days and their sweep marks.
let openMonths = "";
try { openMonths = localStorage.getItem(MONTH_KEY) || ""; } catch (err) { /* no storage */ }
if (openMonths) scanLibrary(openMonths.split(",").filter(Boolean));  // it reports a missing folder itself
</script>
</body></html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "montage-gui"
    # one connection per request left a socket to race at exactly the wrong moment: the
    # page's first status poll after a build started could fail and never retry.
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # keep the console for pipeline output
        pass

    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path.rstrip("/") == "/classic":
                return self._body(classic_page().encode(), "text/html; charset=utf-8")
            if url.path == "/":
                return self._body(PAGE.encode(), "text/html; charset=utf-8")
            if url.path in ("/api/list", "/api/library") and not JOB.busy():
                cancel_clear()  # a scan after a stop starts cleanly
            if url.path == "/api/list":
                query = parse_qs(url.query)
                deep = query.get("deep", ["1"])[0] != "0"
                return self._json(listing(query.get("path", [""])[0], deep,
                                          query.get("orientation", ["any"])[0]))
            if url.path == "/api/browse-folder":
                folder = _pick_folder()
                return self._json({"paths": [folder] if folder else []})
            if url.path == "/api/library":
                query = parse_qs(url.query)
                SCAN.begin()  # the page polls status while this probe runs
                try:
                    view = library_view(query.get("path", [""])[0],
                                        query.get("months", [""])[0],
                                        query.get("orientation", ["any"])[0],
                                        progress=SCAN.step)
                finally:
                    SCAN.clear()  # cleared before the reply, so the bar empties with it
                return self._json(view)
            if url.path == "/api/clips":
                query = parse_qs(url.query)
                return self._json(clips_view(query.get("edl", [""])[0]))
            if url.path.startswith("/thumb/"):
                parts = url.path.split("/")
                if len(parts) == 4 and parts[3].endswith(".jpg"):
                    image = _thumb(unquote(parts[2]), unquote(parts[3][:-4]))
                    return self._body(image.read_bytes(), "image/jpeg")
            if url.path.startswith("/source/"):
                parts = url.path.split("/")  # "", "source", <edl>, <clip>
                if len(parts) == 4:
                    return self._media(source_file(unquote(parts[2]), unquote(parts[3])),
                                       "video/mp4")
            if url.path == "/api/status":
                return self._json({**JOB.snapshot(), "scan": SCAN.snapshot()})
            if url.path == "/api/browse":
                return self._json({"paths": _pick_videos()})
            if url.path.startswith("/output/"):
                return self._output(url.path.split("/", 2)[-1])
        except Cancelled:  # the page's stop button reached a probe
            return self._json({"error": "stopped"}, 400)
        except (ValueError, OSError) as exc:  # unreadable folders are a message, not a crash
            return self._json({"error": str(exc)}, 400)
        self._json({"error": "not found"}, 404)

    def do_HEAD(self) -> None:
        """The headers of the matching GET, no body: what players and ``curl -I`` check first."""
        self.do_GET()  # the body writers below skip when self.command is HEAD

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/stop":
            return self._json({"stopping": JOB.stop()})
        if path not in ("/api/run", "/api/trim"):
            return self._json({"error": "not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._json({"error": "request body is not JSON"}, 400)
        trim = path == "/api/trim"  # a trim renders through the same pane, as one job
        try:
            if trim:
                edl, out, timeline = trim_config(payload.get("edl") or "",
                                                 payload.get("drop") or [],
                                                 payload.get("extend") or {})
            else:
                jobs, music = run_config(payload)
        except (ValueError, OSError) as exc:
            return self._json({"error": str(exc)}, 400)
        if JOB.busy():
            return self._json({"error": "a build is already running"}, 409)
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        JSON_DIR.mkdir(parents=True, exist_ok=True)
        if trim:
            # trim_config above already checked every ask, so each value is a dict of seconds
            grows = any(float(asked.get(side) or 0.0) > 0
                        for asked in (payload.get("extend") or {}).values()
                        for side in ("start", "end"))
            JOB.start_trim(edl, out, timeline,
                           "trimmed" if payload.get("drop") else
                           "extended" if grows else "shortened")
            return self._json({"state": "running", "output": out.name})
        JOB.start(jobs, music)
        self._json({"state": "running"})

    def _json(self, payload: dict, status: int = 200) -> None:
        self._body(json.dumps(payload).encode(), "application/json", status)

    def _body(self, data: bytes, ctype: str, status: int = 200,
              extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _output(self, name: str) -> None:
        """One finished montage, by name, from the outputs folder alone."""
        path = (VIDEO_DIR / name).resolve()
        if path.parent != VIDEO_DIR.resolve() or not path.is_file():
            return self._json({"error": "not found"}, 404)
        self._media(path, "video/mp4")

    def _media(self, path: Path, ctype: str) -> None:
        """One media file, streamed in chunks and answered range by range.

        A player opening a 46 MB file reads its header, then seeks; sending the whole file
        for that costs memory on this side and bandwidth on the other. ``Range`` gives it
        just the bytes it asks for, and no request ever loads the file into memory.
        """
        size = path.stat().st_size
        asked = self.headers.get("Range")
        span = _byte_range(asked, size)
        if asked and span is None:  # a range past the end, or not bytes at all
            return self._body(b"", ctype, 416, {"Content-Range": f"bytes */{size}"})
        start, end = span if span else (0, size - 1)
        self.send_response(206 if span else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command == "HEAD":  # the headers above are the answer: do not open the file
            return
        left = end - start + 1
        try:
            with path.open("rb") as fh:
                fh.seek(start)
                while left > 0:
                    block = fh.read(min(CHUNK, left))
                    if not block:  # the file shrank under us: stop at what was promised
                        break
                    self.wfile.write(block)
                    left -= len(block)
        except (BrokenPipeError, ConnectionResetError):  # the player sought elsewhere
            return


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    missing = [b for b in BINARIES if not have(b)]
    if missing:
        log(f"warning: {' and '.join(missing)} not on PATH; builds will fail "
            f"(set PATH or MONTAGE_FFMPEG/MONTAGE_FFPROBE)")
    set_log_sink(JOB.append)
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    log(f"GUI at {url} - Ctrl+C to stop")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        set_log_sink(None)
