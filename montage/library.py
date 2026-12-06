"""Date- and orientation-aware library scan: folders -> dated, oriented entries.

Date resolution, most trustworthy first:

1. **filename**, which is local wall-clock time and needs no subprocess --
   ``DJI_YYYYMMDDHHMMSS``, ``YYYYMMDD_HHMMSS`` (Samsung), ``YYYYMMDDHHMMSS_*``,
   ``VID_YYYYMMDD_HHMMSS`` (Insta360), ``dji_export_YYYYMMDD_HHMMSS``;
2. the container's ``creation_time``, which is **UTC**: it is converted to the local zone
   before the calendar day is taken, or an evening clip lands on the wrong day;
3. file mtime, kept last and flagged ``date_source="mtime"`` because copying and syncing
   rewrite it.

Folder names are never trusted: ``2025 02 and Before Feb`` routinely holds 2024 clips.

Orientation comes from displayed dimensions. Portrait footage is usually coded 1920x1080
with a -90 rotation, so width and height are swapped when ``|rotation| % 180 == 90`` --
the same rule ``probe.py`` applies.

Known limits: ``.insv``/``.lrv`` are not in ``VIDEO_EXT``, so raw Insta360 footage is
invisible until exported; one day can span several cameras and merge here; LRV proxies
re-encode moments that already exist as full-resolution clips (they are excluded).
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import mp4
from .probe import VIDEO_EXT
from .util import FFPROBE, MontageError, cache_root, json_dir, load, log, run, save

CACHE_NAME = "dates"
CACHE_VERSION = 2  # bumped whenever a cached column changes meaning
SKIP_DIRS = {"thumb", "thumbs", "thumbnail", "thumbnails"}
ORIENTATIONS = ("any", "vertical", "square", "horizontal")
DAY_READY = 3  # at least this many videos on a day and it can be a day montage

_LOWRES = re.compile(r"^local_.*_720p\.(mp4|mov)$", re.I)
_EXPORT = re.compile(r"^dji_export_", re.I)
_PROXY = re.compile(r"^LRV_", re.I)
_TRASHED = ".trashed"

_NAME_PATTERNS = (
    re.compile(r"^(?:PRO_)?VID_(\d{8})_(\d{6})", re.I),           # Insta360 VID_20250530_221838
    re.compile(r"^(?:dji_export_|DJI_)(\d{8})_?(\d{6})", re.I),   # DJI_20261108173515, exports
    re.compile(r"^(\d{8})_(\d{6})"),                              # Samsung 20240209_134025
    re.compile(r"^(\d{14})[_\.]"),                                # 20250705134624_000011
)


# --------------------------------------------------------------------------- dates


def plausible(stamp: datetime | None) -> datetime | None:
    """Reject stamps that cannot be capture times (typos, epochs, future dates)."""
    if stamp is None:
        return None
    now = datetime.now(tz=stamp.tzinfo)
    if stamp.year < 1990 or stamp > now + timedelta(days=2):
        return None
    return stamp


def name_date(name: str) -> datetime | None:
    """Local capture time encoded in a camera filename, when the name carries one."""
    text = Path(name).name
    for pattern in _NAME_PATTERNS:
        hit = pattern.match(text)
        if not hit:
            continue
        digits = "".join(hit.groups())
        if len(digits) != 14:
            continue
        try:
            stamp = datetime.strptime(digits, "%Y%m%d%H%M%S")
        except ValueError:  # 20261332_... is not a date
            continue
        return plausible(stamp)
    return None


def parse_creation(value: str | None) -> datetime | None:
    """``creation_time`` as an aware datetime; ffprobe emits Z and offset forms."""
    text = (value or "").strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        try:
            stamp = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp


def local_when(stamp: datetime | None, tz=None) -> datetime | None:
    """The same instant in a local zone (the system zone unless one is given)."""
    if stamp is None:
        return None
    if stamp.tzinfo is None:
        return stamp if tz is None else stamp.replace(tzinfo=tz)
    return stamp.astimezone(tz)


def parse_month(text: str) -> str:
    try:
        return datetime.strptime((text or "").strip(), "%Y-%m").strftime("%Y-%m")
    except ValueError as exc:
        raise ValueError(f"month must look like 2026-11, not {text!r}") from exc


def parse_months(value) -> list[str]:
    """The months a request names: "2026-11", "2026-10,2026-11", or a list of either."""
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    months = {parse_month(str(item)) for item in items if str(item).strip()}
    if not months:
        raise ValueError("pick a month to build from")
    return sorted(months)


def parse_day(text: str) -> str:
    try:
        return datetime.strptime((text or "").strip(), "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"day must look like 2026-11-08, not {text!r}") from exc


def _stamp(path: Path, row: dict) -> tuple[datetime | None, str]:
    """Capture time and where it came from: filename, then header, then mtime.

    The one reading of "when was this shot" that :class:`Library` and
    :func:`capture_day` share, so a cached row and a fresh read never disagree.
    """
    stamp = name_date(path.name)  # naive local wall-clock
    if stamp is not None:
        return stamp, "filename"
    stamp = plausible(local_when(parse_creation(row.get("taken"))))
    if stamp is not None:
        return stamp, "meta"
    try:
        stamp = plausible(datetime.fromtimestamp(path.stat().st_mtime))
    except OSError:
        return None, "mtime"
    return stamp, "mtime"


def capture_day(path: str | Path) -> str | None:
    """The day one file was shot: filename, then the MP4 header, then mtime.

    Naming a montage must not cost an ffprobe per file, so this reads only what is free:
    the camera timestamp in the name, the header's ``creation_time`` (in process), and as a
    last resort the file's own date -- the same order :class:`Library` trusts. Pass a cache
    root to :func:`span_of` when the reads should be kept for later scans.
    """
    path = Path(path)
    row = {} if name_date(path.name) else (mp4.manifest(path) or {})
    stamp, _ = _stamp(path, row)
    return stamp.strftime("%Y-%m-%d") if stamp else None


def span(days) -> str:
    """The tightest date label that still covers the footage.

    ``2026-11-08`` when every clip comes from one day, ``2026-11`` when the days sit in one
    month, and ``2025-02_2026-11`` when the montage was cut across months -- so a filename
    always states the range of months and years it was made from.
    """
    seen = sorted({str(day)[:10] for day in days
                   if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(day or ""))})
    if not seen:
        return ""
    if len(seen) == 1:
        return seen[0]
    months = sorted({day[:7] for day in seen})
    return months[0] if len(months) == 1 else f"{months[0]}_{months[-1]}"


def span_of(paths, cache: str | Path | None = None) -> str:
    """The same label for a set of files, from the dates they carry.

    With a cache root the days come from -- and are written into -- the library's
    metadata cache, so naming a build also fills the date and orientation rows a later
    day or month scan would otherwise read again.
    """
    paths = [Path(path) for path in paths]
    if cache is None:
        return span(capture_day(path) for path in paths)
    return span(Library(cache=cache).days(paths).values())


# ---------------------------------------------------------------------- orientation


def displayed_dims(width: int, height: int, rotation: float = 0) -> tuple[int, int]:
    """Swap coded dimensions for a quarter-turn rotation, as a player displays them."""
    if width and height and abs(int(rotation)) % 180 == 90:
        return height, width
    return width, height


def orientation_of(width: int, height: int, square_tol: float = 0.04) -> str:
    if not width or not height:
        return "unknown"
    ratio = width / height
    if abs(ratio - 1.0) <= square_tol:
        return "square"
    return "vertical" if height > width else "landscape"


def matches(entry: dict, orientation: str = "any") -> bool:
    """Filter one entry; "horizontal" is the user-facing name for landscape."""
    if orientation in (None, "", "any"):
        return True
    if orientation == "horizontal":
        return entry.get("orientation") == "landscape"
    return entry.get("orientation") == orientation


# ----------------------------------------------------------------------- discovery


def excluded(path: Path, include_exports: bool = False, include_lowres: bool = False,
             skips: tuple[str, ...] = ()) -> str | None:
    """Why a file stays out of the library, or None when it is eligible."""
    name = path.name
    if name.startswith(_TRASHED):
        return "trashed"
    if _PROXY.match(name):
        return "proxy"
    if _EXPORT.match(name) and not include_exports:
        return "export"
    if _LOWRES.match(name) and not include_lowres:
        return "lowres"
    for pattern in skips:
        if fnmatch.fnmatch(name.lower(), pattern.lower()):
            return f"skip {pattern}"
    return None


def _probe_meta(path: Path) -> dict:
    """Size, rotation, duration and creation_time; {} if unreadable.

    The MP4/MOV header answers without a subprocess; anything else (or anything the
    header cannot describe) goes to ffprobe.
    """
    native = mp4.manifest(path)
    if native is not None:
        width, height = displayed_dims(native["width"], native["height"], native["rotation"])
        return {"width": width, "height": height, "rotation": native["rotation"],
                "duration": native["duration"], "taken": native["taken"]}
    try:
        raw = run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "stream=width,height:stream_side_data=rotation:"
                   "format=duration:format_tags=creation_time",
                   "-of", "json", str(path)])
        data = json.loads(raw or b"{}")
    except (MontageError, ValueError, OSError):
        return {}
    stream = next(iter(data.get("streams") or []), None) or {}
    rotation = 0
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = int(float(side["rotation"]))
            except (TypeError, ValueError):
                rotation = 0
    width, height = displayed_dims(int(stream.get("width") or 0),
                                   int(stream.get("height") or 0), rotation)
    try:
        duration = round(float((data.get("format") or {}).get("duration") or 0), 3)
    except (TypeError, ValueError):
        duration = 0.0
    return {"width": width, "height": height, "rotation": rotation,
            "duration": duration,
            "taken": ((data.get("format") or {}).get("tags") or {}).get("creation_time")}


def _walk(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if not d.startswith(".") and d.lower() not in SKIP_DIRS)
        for name in sorted(filenames):
            if Path(name).suffix.lower() in VIDEO_EXT:
                found.append(Path(dirpath) / name)
    return found


def _roots(roots) -> list[str]:
    if isinstance(roots, (str, Path)):
        roots = [roots]
    return [str(Path(r).expanduser()) for r in roots if str(r).strip()]


# ------------------------------------------------------------------------ the scan


class Library:
    """A folder tree scanned for capture dates and orientations, with a metadata cache."""

    def __init__(self, cache: str | Path | None = None, include_exports: bool = False,
                 include_lowres: bool = False, skips: tuple[str, ...] = (),
                 workers: int = 8, progress=None):
        self.cache = cache_root(cache)
        self.include_exports = include_exports
        self.include_lowres = include_lowres
        self.skips = tuple(skips)
        self.workers = max(1, int(workers))
        self.progress = progress  # a caller drawing a bar: (done, total, file name)
        self.probed = 0  # files this instance had to read; all cached means nothing was

    def files(self, roots) -> list[Path]:
        found: list[Path] = []
        for root in _roots(roots):
            path = Path(root)
            if path.is_file():
                if path.suffix.lower() in VIDEO_EXT:
                    found.append(path)
            elif path.is_dir():
                found.extend(_walk(path))
            else:
                raise FileNotFoundError(f"no such folder: {path}")
        kept = [p for p in dict.fromkeys(found)
                if not excluded(p, self.include_exports, self.include_lowres, self.skips)]
        return sorted(kept, key=str)

    # -- metadata cache

    def _cache_rows(self) -> dict:
        # cache/json/dates.json now; cache/dates.json for a cache written before that
        data = (load(json_dir(self.cache), CACHE_NAME)
                or load(self.cache, CACHE_NAME) or {})
        if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
            return {}  # written by an older reading of the files: scan again
        rows = data.get("files")
        return rows if isinstance(rows, dict) else {}

    def _save_cache(self, rows: dict) -> None:
        try:
            save(json_dir(self.cache), CACHE_NAME, {"version": CACHE_VERSION, "files": rows})
        except OSError as exc:  # a read-only project folder must not kill a scan
            log(f"library: could not write cache ({exc})")

    def metadata(self, paths: list[Path]) -> dict[str, dict]:
        """Cached ffprobe rows for these files, probing only what is new or changed."""
        cache = self._cache_rows()
        rows: dict[str, dict] = {}
        todo: list[Path] = []
        for path in paths:
            try:
                stat = path.stat()
            except OSError:
                continue
            hit = cache.get(str(path))
            if (hit and hit.get("size") == stat.st_size
                    and abs(float(hit.get("mtime") or 0) - stat.st_mtime) < 1.0):
                rows[str(path)] = hit
            else:
                todo.append(path)
        if todo:
            self.probed += len(todo)  # the page shows a cached badge when a scan probes none
            log(f"library: probing {len(todo)} of {len(paths)} file(s) for dates and orientation")
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for done, (path, meta) in enumerate(zip(todo, pool.map(_probe_meta, todo)), 1):
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    row = {"size": stat.st_size, "mtime": stat.st_mtime, **meta}
                    cache[str(path)] = row
                    rows[str(path)] = row
                    if self.progress is not None:  # the page's bar: one step per file
                        self.progress(done, len(todo), path.name)
                    if done % 200 == 0 or done == len(todo):
                        log(f"library: {done}/{len(todo)} probed - {path}")
            self._save_cache(cache)
        return rows

    def days(self, paths: list[Path]) -> dict[str, str]:
        """The day each file was shot, filling the cache a scan would read.

        Every file gets a header read here, including the ones whose name already carries
        a date, because the same row holds the dimensions a day or month scan needs.
        """
        rows = self.metadata(paths)
        found: dict[str, str] = {}
        for path in paths:
            stamp, _ = _stamp(path, rows.get(str(path)) or {})
            if stamp is not None:
                found[str(path)] = stamp.strftime("%Y-%m-%d")
        return found

    def orientation_map(self, paths: list[Path], probe: bool = False) -> dict[str, str | None]:
        """Orientation per path; probe=False answers only from what the cache knows."""
        rows = self.metadata(paths) if probe else self._cache_rows()
        found: dict[str, str | None] = {}
        for path in paths:
            row = rows.get(str(path)) or {}
            width, height = int(row.get("width") or 0), int(row.get("height") or 0)
            found[str(path)] = orientation_of(width, height) if width and height else None
        return found

    # -- entries

    def entries(self, roots) -> list[dict]:
        paths = self.files(roots)
        if not paths:
            return []
        rows = self.metadata(paths)
        out = []
        for path in paths:
            entry = self._entry(path, rows.get(str(path)) or {})
            if entry is not None:
                out.append(entry)
        return out

    @staticmethod
    def _entry(path: Path, row: dict) -> dict | None:
        stamp, source = _stamp(path, row)
        if stamp is None:  # nothing believable: the file cannot be placed on a calendar
            return None
        width, height = int(row.get("width") or 0), int(row.get("height") or 0)
        try:
            size = int(row.get("size") or path.stat().st_size)
        except OSError:
            size = int(row.get("size") or 0)
        return {
            "path": str(path),
            "name": path.name,
            "size": size,
            "duration": float(row.get("duration") or 0.0),
            "day": stamp.strftime("%Y-%m-%d"),
            "month": stamp.strftime("%Y-%m"),
            "hour": stamp.hour,
            "time": stamp.strftime("%H:%M:%S"),
            "date_source": source,
            "width": width,
            "height": height,
            "ar": round(width / height, 4) if width and height else 0.0,
            "orientation": orientation_of(width, height),
        }


# ------------------------------------------------------------------------- census


def day_ready(total: int) -> bool:
    """Whether a day holds enough footage to be cut on its own: the panel's day-ready."""
    return int(total) >= DAY_READY


def by_day(entries: list[dict], month: str | None = None,
           orientation: str = "any") -> dict[str, list[dict]]:
    """Eligible entries per day, oldest clip first."""
    table: dict[str, list[dict]] = {}
    for entry in entries:
        if month and entry["month"] != month:
            continue
        if not matches(entry, orientation):
            continue
        table.setdefault(entry["day"], []).append(entry)
    for bucket in table.values():
        bucket.sort(key=lambda e: (e["time"], e["name"]))
    return table


def census(entries: list[dict], month: str | None = None, orientation: str = "any",
           with_entries: bool = False) -> dict:
    """``{month: {day: {total, vertical, horizontal, square, duration, size}}}``."""
    table: dict[str, dict[str, dict]] = {}
    for entry in entries:
        if month and entry["month"] != month:
            continue
        if not matches(entry, orientation):
            continue
        days = table.setdefault(entry["month"], {})
        row = days.setdefault(entry["day"], {"total": 0, "vertical": 0, "horizontal": 0,
                                            "square": 0, "duration": 0.0, "size": 0,
                                            "entries": [] if with_entries else None})
        row["total"] += 1
        if entry["orientation"] == "vertical":
            row["vertical"] += 1
        elif entry["orientation"] == "square":
            row["square"] += 1
        else:  # landscape and anything unprobed still counts as horizontal footage
            row["horizontal"] += 1
        row["duration"] = round(row["duration"] + float(entry.get("duration") or 0), 3)
        row["size"] += int(entry.get("size") or 0)
        if with_entries:
            row["entries"].append(entry)
    return table


def month_summary(entries: list[dict], orientation: str = "any") -> list[dict]:
    """Per month: how much footage there is, ready for a picker or a GUI."""
    table = census(entries, orientation=orientation)
    out = []
    for month, days in sorted(table.items()):
        out.append({
            "month": month,
            "days": len(days),
            "total": sum(d["total"] for d in days.values()),
            "vertical": sum(d["vertical"] for d in days.values()),
            "horizontal": sum(d["horizontal"] + d["square"] for d in days.values()),
        })
    return out


def dates_summary(entries: list[dict]) -> dict[str, int]:
    """How each capture date was established -- a census of guesses, for the CLI."""
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["date_source"]] = counts.get(entry["date_source"], 0) + 1
    return counts
