"""Local browser GUI: python -m montage gui."""
from __future__ import annotations

import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import agent, library, pick
from .probe import VIDEO_EXT
from .util import FFMPEG, FFPROBE, have, log, set_log_sink

OUT_DIR = Path("montage_out")
BINARIES = (FFMPEG, FFPROBE)  # honours MONTAGE_FFMPEG / MONTAGE_FFPROBE
_DIALOG_LOCK = threading.Lock()
MAX_LIST = 2000
MAX_DIRS = 4000
MAX_DEPTH = 6


def _num(value, default: float, lo: float, hi: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, number))


def _int(value, default: int, lo: int, hi: int) -> int:
    return int(round(_num(value, default, lo, hi)))


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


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
    known = library.Library(cache="cache").orientation_map(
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


def _pick_videos() -> list[str]:
    """Explorer's file dialog, opened by the process that can see the files."""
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
            patterns = " ".join(f"*{ext}" for ext in sorted(VIDEO_EXT))
            chosen = filedialog.askopenfilenames(
                title="Choose video files", filetypes=[("Video files", patterns)])
        finally:
            root.destroy()
        return [str(p) for p in chosen or [] if Path(str(p)).suffix.lower() in VIDEO_EXT]
    finally:
        _DIALOG_LOCK.release()


def _pick_folder() -> str | None:
    """Explorer's folder dialog, opened by the process that can see the files."""
    if not _DIALOG_LOCK.acquire(blocking=False):
        raise ValueError("a file dialog is already open")
    try:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as exc:
            raise ValueError("this Python has no tkinter; type the path instead") from exc
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            raise ValueError("no desktop here; run the server on the machine with the videos") from exc
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            chosen = filedialog.askdirectory(title="Choose a folder of videos")
        finally:
            root.destroy()
        return str(chosen) if chosen else None
    finally:
        _DIALOG_LOCK.release()


def job_config(payload: dict) -> tuple[list[str], dict, str | None]:
    """Validate a GUI request into agent.run arguments."""
    sources = [str(Path(s).expanduser().resolve()) for s in payload.get("sources") or []]
    if not sources:
        raise ValueError("select at least one video file")
    for source in sources:
        if not Path(source).is_file():
            raise ValueError(f"not a file: {source}")

    music = payload.get("music") or None
    if music:
        music = str(Path(music).expanduser().resolve())
        if not Path(music).is_file():
            raise ValueError(f"music file not found: {music}")

    cfg = {
        "target": _num(payload.get("target"), 45.0, 2.0, 3600.0),
        "per_source": int(_num(payload.get("per_source"), 2, 1, 50)),
        "min_dur": _num(payload.get("min_dur"), 2.0, 0.5, 30.0),
        "max_dur": _num(payload.get("max_dur"), 8.0, 1.0, 60.0),
        "width": int(_num(payload.get("width"), 1920, 240, 4096)),
        "height": int(_num(payload.get("height"), 1080, 240, 4096)),
        "fit": payload.get("fit") if payload.get("fit") in ("pad", "fill") else "pad",
    }
    cfg["max_dur"] = max(cfg["max_dur"], cfg["min_dur"])
    return sources, cfg, music


def _check_roots(value) -> list[str]:
    """One or more folders, given as a list or a semicolon/comma separated string."""
    roots = value if isinstance(value, (list, tuple)) else str(value or "").replace(";", ",").split(",")
    roots = [str(Path(r.strip()).expanduser()) for r in roots if str(r).strip()]
    if not roots:
        raise ValueError("give at least one folder to scan")
    for root in roots:
        if not Path(root).is_dir():
            raise ValueError(f"not a folder: {root}")
    return roots


def library_view(root_text, month: str | None = None, orientation: str = "any") -> dict:
    """Months and days with counts, for the Dates panel."""
    roots = _check_roots(root_text)
    entries = library.Library(cache="cache").entries(roots)
    months = library.month_summary(entries, orientation)
    if not months:
        return {"roots": roots, "total": 0, "months": [], "month": None, "days": [],
                "date_sources": {}}
    wanted = library.parse_month(month) if month else months[-1]["month"]
    table = library.census(entries, month=wanted, orientation=orientation).get(wanted, {})
    days = [{"day": day, "total": row["total"], "vertical": row["vertical"],
             "horizontal": row["horizontal"] + row["square"],
             "minutes": round(row["duration"] / 60, 1)}
            for day, row in sorted(table.items())]
    return {"roots": roots, "total": len(entries), "months": months, "month": wanted,
            "days": days, "date_sources": library.dates_summary(entries)}


def date_config(payload: dict) -> tuple[list[dict], str | None]:
    """Resolve a day/month request into build jobs -- two of them when splitting."""
    mode = (payload.get("mode") or "").lower()
    if mode not in ("day", "month"):
        raise ValueError(f"unknown mode: {mode!r}")
    roots = _check_roots(payload.get("roots") or payload.get("root") or "")
    entries = library.Library(cache="cache").entries(roots)
    if not entries:
        raise ValueError(f"no videos found in {', '.join(roots)}")

    music = payload.get("music") or None
    if music:
        music = str(Path(music).expanduser().resolve())
        if not Path(music).is_file():
            raise ValueError(f"music file not found: {music}")

    wanted = str(payload.get("orientation") or "any")
    split = bool(payload.get("split"))
    orientations = ["vertical", "horizontal"] if split else [wanted]
    per_source = _int(payload.get("per_source"), 2, 1, 50)
    target = float(payload.get("target") or 0) or None
    videos = _int(payload.get("videos"), 8, 1, 100)
    max_clips = _int(payload.get("max_clips"), 10, 1, 200)

    jobs: list[dict] = []
    for orientation in orientations:
        try:
            if mode == "day":
                day = library.parse_day(str(payload.get("date") or ""))
                picks = pick.day_picks(entries, day, max_clips=max_clips,
                                       orientation=orientation,
                                       force=bool(payload.get("force")))
                stem = day
            else:
                month = library.parse_month(str(payload.get("month") or ""))
                picks = pick.month_spread(entries, month, videos=videos,
                                          orientation=orientation)
                stem = month
        except ValueError as exc:
            if not split:
                raise
            log(f"{orientation}: {exc}")
            continue
        shape = pick.shape_for(orientation)
        if payload.get("width") or payload.get("height"):
            fit = payload.get("fit") if payload.get("fit") in ("pad", "fill") else shape["fit"]
            shape = {"width": _int(payload.get("width"), shape["width"], 240, 4096),
                     "height": _int(payload.get("height"), shape["height"], 240, 4096),
                     "fit": fit}
        cfg = {"target": target or len(picks) * pick.SECONDS_PER_VIDEO,
               "per_source": per_source, **shape}
        suffix = orientation if split else ("day" if mode == "day" else "spread")
        out = OUT_DIR / f"{stem}_{suffix}.mp4"
        jobs.append({"sources": [p["path"] for p in picks], "cfg": cfg, "out": out,
                     "timeline": out.with_suffix(".edl.json"),
                     "label": f"{stem} {orientation} ({len(picks)} file(s))"})
    if not jobs:
        raise ValueError(f"nothing to build for {payload.get('date') or payload.get('month')}")
    return jobs, music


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

    def start(self, jobs: list[dict], music: str | None) -> None:
        """Queue one or more builds (a split orientation run is two) on a worker thread."""
        with self.lock:
            self.state, self.lines = "running", []
            self.report = self.error = self.output = None
            self.outputs = []
        threading.Thread(target=self._work, args=(jobs, music), daemon=True).start()

    def _work(self, jobs: list[dict], music: str | None) -> None:
        try:
            bed = {"file": music, "offset": 0.0, "volume": 0.45} if music else None
            parts, names = [], []
            for job in jobs:
                log(f"--- {job.get('label') or 'montage'}")
                report = agent.run(job["sources"], cfg=job["cfg"], out=job["out"],
                                   timeline=job["timeline"], music=bed)
                name = Path(report["output"]).name if report["output"] else None
                if name:
                    names.append(name)
                parts.append({"label": job.get("label"), "clips": report["clips"],
                              "duration": report["duration"], "target": report["target"],
                              "output": name})
            with self.lock:
                self.report = {
                    "clips": sum(p["clips"] for p in parts),
                    "duration": round(sum(p["duration"] for p in parts), 2),
                    "target": round(sum(p["target"] for p in parts), 2),
                    "parts": parts,
                }
                self.outputs = names
                self.output = names[0] if names else None
                self.state = "done"
        except Exception as exc:  # surface any failure to the page
            with self.lock:
                self.error = str(exc)
                self.state = "error"

    def append(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)

    def snapshot(self) -> dict:
        with self.lock:
            outputs = [f"/output/{name}?v={int((OUT_DIR / name).stat().st_mtime)}"
                       for name in self.outputs if (OUT_DIR / name).exists()]
            return {"state": self.state, "lines": self.lines[-200:], "report": self.report,
                    "error": self.error, "output": outputs[0] if outputs else None,
                    "outputs": outputs, "missing": [b for b in BINARIES if not have(b)]}


JOB = Job()

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Montage</title>
<link rel="icon" href="data:,">
<style>
  :root { color-scheme: light dark; --line:#8884; --accent:#2563eb; }
  body { font:14px/1.5 system-ui,-apple-system,sans-serif; margin:0; padding:22px; max-width:1000px; }
  h1 { font-size:19px; margin:0 0 2px; }
  .muted { opacity:.65; font-size:13px; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  input[type=text], input[type=number], select { padding:6px 8px; border:1px solid var(--line);
    border-radius:6px; font:inherit; background:transparent; color:inherit; }
  button { padding:6px 11px; border:1px solid var(--line); border-radius:6px; background:transparent;
    color:inherit; font:inherit; cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  button:disabled { opacity:.5; cursor:default; }
  button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
  .panel { border:1px solid var(--line); border-radius:10px; padding:12px; margin-top:14px; }
  .list { max-height:210px; overflow:auto; margin-top:8px; }
  .list label { display:flex; gap:8px; align-items:center; padding:2px 0; }
  .dir { cursor:pointer; color:var(--accent); padding:1px 0; }
  pre { background:#8881; padding:10px; border-radius:8px; max-height:200px; overflow:auto;
    font-size:12px; margin:8px 0 0; white-space:pre-wrap; }
  video { width:100%; max-height:420px; background:#000; border-radius:8px; margin-top:10px; }
  #sel { max-height:190px; overflow-y:auto; }
  #sel .row { justify-content:space-between; border-bottom:1px solid var(--line); padding:1px 0; }
</style></head><body>
<h1>Montage</h1>
<div class="muted">Pick one or more folders, tick the videos, build. Only video files are listed.</div>

<div class="panel">
  <div class="row">
    <input id="path" type="text" style="flex:1;min-width:300px" placeholder="folder path">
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
  <div id="videos" class="list"></div>
  <div class="row" style="margin-top:10px">
    <button onclick="addAll()">Add all shown</button>
    <button onclick="clearSel()">Clear</button>
    <span id="selinfo" class="muted"></span>
  </div>
  <div id="sel" class="list"></div>
</div>

<div class="panel">
  <div class="row">
    <input id="libroot" type="text" style="flex:1;min-width:300px" placeholder="folders to scan for dates (semicolon separated)">
    <button onclick="scanLibrary()">Scan library</button>
  </div>
  <div class="muted" style="margin-top:6px">Days with more than 5 videos are marked day-ready. Spread picks 5-20 files across the month.</div>
  <div id="months" class="list"></div>
  <div id="days" class="list"></div>
  <div class="row" style="margin-top:10px">
    <label><input id="maxclips" type="number" value="10" min="1" max="40" style="width:56px"> clips/day</label>
    <label><input id="videos" type="number" value="8" min="5" max="20" style="width:56px"> videos/month</label>
    <label class="muted"><input id="split" type="checkbox"> split vertical / horizontal</label>
    <span id="planinfo" class="muted"></span>
  </div>
</div>

<div class="panel">
  <div class="row">
    <label><input id="target" type="number" value="45" min="2" step="1" style="width:76px"> seconds</label>
    <label><input id="persource" type="number" value="2" min="1" max="10" style="width:56px"> per file</label>
    <label><input id="mindur" type="number" value="2" min="0.5" step="0.5" style="width:66px"> clip min</label>
    <label><input id="maxdur" type="number" value="8" min="1" step="0.5" style="width:66px"> clip max</label>
    <select id="orient">
      <option value="1920x1080:pad">landscape 16:9</option>
      <option value="1080x1920:fill">vertical 9:16</option>
      <option value="1080x1080:fill">square 1:1</option>
    </select>
  </div>
  <div class="row" style="margin-top:8px">
    <input id="music" type="text" style="flex:1;min-width:260px" placeholder="music file (optional)">
  </div>
  <div class="row" style="margin-top:12px">
    <button id="run" class="primary" onclick="start()">Build montage</button>
    <span id="state" class="muted">ready</span>
  </div>
  <pre id="log"></pre>
</div>

<div class="panel" id="result" style="display:none">
  <strong id="rsummary"></strong>
  <video id="player" controls></video>
  <div class="row" style="margin-top:8px"><a id="dl" download>download mp4</a></div>
  <div id="more" class="row" style="margin-top:8px"></div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const sel = new Map();
let cur = { path: "", parent: "", dirs: [], videos: [], deep: true };
let orient = "any";
let lib = { root: "", month: null, months: [], days: [], total: 0 };
const mb = (n) => (n / 1048576).toFixed(1) + " MB";
const setState = (t) => { $("state").textContent = t; };

async function scan(target) {
  const path = target ?? $("path").value;
  const deep = $("deep").checked ? "1" : "0";
  const res = await fetch("/api/list?path=" + encodeURIComponent(path) + "&deep=" + deep + "&orientation=" + encodeURIComponent(orient));
  const data = await res.json();
  if (!res.ok) { $("scaninfo").textContent = data.error || "scan failed"; return; }
  cur = data;
  $("path").value = data.path;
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
  const el = $("videos");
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
      if (box.checked) sel.set(v.path, v.rel); else sel.delete(v.path);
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
  sel.forEach((rel, path) => {
    const row = document.createElement("div");
    row.className = "row";
    const name = document.createElement("span");
    name.textContent = rel; name.title = path;
    const x = document.createElement("button");
    x.textContent = "\\u2715"; x.title = "remove";
    x.onclick = () => { sel.delete(path); renderSel(); renderVideos(); };
    row.append(name, x);
    el.append(row);
  });
}

function addAll() {
  cur.videos.forEach((v) => { if (!v.excluded) sel.set(v.path, v.rel); });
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
    data.paths.forEach((p) => sel.set(p, p.split(/[\\/]/).pop()));
    renderSel(); renderVideos();
    setState("ready");
  } catch (err) { setState("error: " + err.message); }
}

async function start() {
  if (!sel.size) { setState("select at least one video first"); return; }
  const [size, fit] = $("orient").value.split(":");
  const [width, height] = size.split("x").map(Number);
  const payload = {
    sources: [...sel.keys()],
    target: Number($("target").value), per_source: Number($("persource").value),
    min_dur: Number($("mindur").value), max_dur: Number($("maxdur").value),
    width, height, fit, music: $("music").value.trim(),
  };
  $("run").disabled = true;
  setState("starting\\u2026");
  const res = await fetch("/api/run", { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  const data = await res.json();
  if (!res.ok) { $("run").disabled = false; setState("error: " + (data.error || "could not start")); return; }
  poll();
}

let timer = null;
async function poll() {
  clearTimeout(timer);
  const data = await (await fetch("/api/status")).json();
  $("log").textContent = data.lines.join("\\n");
  $("log").scrollTop = $("log").scrollHeight;
  if (data.state === "running") {
    $("run").disabled = true;
    setState("working\\u2026");
    timer = setTimeout(poll, 800);
    return;
  }
  $("run").disabled = $("run").dataset.blocked === "1";
  if (data.state === "error") { setState("error: " + data.error); return; }
  if (data.state === "done" && data.output) {
    const r = data.report;
    setState("done");
    $("result").style.display = "";
    $("player").src = data.output;
    $("dl").href = data.output;
    $("rsummary").textContent = r.clips + " clips \\u00b7 " + r.duration + "s (target " + r.target + "s)";
    const more = $("more");
    more.textContent = "";
    (data.outputs || []).slice(1).forEach((url) => {
      const a = document.createElement("a");
      a.href = url; a.download = "";
      a.textContent = decodeURIComponent(url.split("/").pop().split("?")[0]);
      more.append(a);
    });
  } else { setState("ready"); }
}

async function checkEnv() {
  const data = await (await fetch("/api/status")).json();
  if (data.missing && data.missing.length) {
    $("run").dataset.blocked = "1";
    $("run").disabled = true;
    setState("cannot build: " + data.missing.join(" + ") + " not on PATH");
  }
}

function setOrient(value) {
  orient = value;
  $("oany").classList.toggle("on", value === "any");
  $("ov").classList.toggle("on", value === "vertical");
  $("oh").classList.toggle("on", value === "horizontal");
  if (value === "vertical") $("orient").value = "1080x1920:fill";
  if (value === "horizontal") $("orient").value = "1920x1080:pad";
  scan();
}

async function pickDialog() {
  setState("opening folder dialog...");
  try {
    const res = await fetch("/api/browse-folder");
    const data = await res.json();
    if (!res.ok) { setState("error: " + data.error); return null; }
    setState("ready");
    return data.path || null;
  } catch (err) { setState("error: " + err.message); return null; }
}

async function chooseFolder() {
  const chosen = await pickDialog();
  if (!chosen) return;
  $("path").value = chosen;
  $("libroot").value = chosen;
  await scan(chosen);
}

async function selectFolder(path) {
  const chosen = path || await pickDialog();
  if (!chosen) return;
  $("path").value = chosen;
  $("libroot").value = chosen;
  const res = await fetch("/api/list?path=" + encodeURIComponent(chosen) +
    "&deep=1&orientation=" + encodeURIComponent(orient));
  const data = await res.json();
  if (!res.ok) { $("scaninfo").textContent = data.error || "scan failed"; return; }
  cur = data;
  $("path").value = data.path;
  renderVideos();
  cur.videos.forEach((v) => { if (!v.excluded) sel.set(v.path, v.rel); });
  renderSel();
  $("scaninfo").textContent = data.videos.length + " video file(s), " + sel.size + " selected";
}

async function scanLibrary(month) {
  const root = $("libroot").value.trim() || $("path").value.trim();
  if (!root) { $("planinfo").textContent = "type a folder to scan"; return; }
  $("planinfo").textContent = "scanning" + (month ? " " + month : "") + "... the first scan probes every file";
  const url = "/api/library?path=" + encodeURIComponent(root) +
    "&orientation=" + encodeURIComponent(orient) + (month ? "&month=" + encodeURIComponent(month) : "");
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) { $("planinfo").textContent = data.error || "scan failed"; return; }
  lib = data;
  renderMonths();
  renderDays();
  const src = Object.entries(data.date_sources || {}).map(([k, v]) => k + " " + v).join(", ");
  $("planinfo").textContent = data.total + " video(s) in " + data.months.length +
    " month(s)" + (src ? " | dates from " + src : "");
}

function renderMonths() {
  const el = $("months");
  el.textContent = "";
  if (!lib.months || !lib.months.length) {
    const none = document.createElement("div");
    none.className = "muted"; none.textContent = "no videos found";
    el.append(none); return;
  }
  lib.months.forEach((m) => {
    const row = document.createElement("div");
    row.className = "dir";
    row.textContent = (m.month === lib.month ? "[x] " : "[ ] ") + m.month + " - " + m.total +
      " videos, " + m.days + " days, " + m.vertical + "V/" + m.horizontal + "H";
    row.onclick = () => scanLibrary(m.month);
    el.append(row);
  });
}

function renderDays() {
  const el = $("days");
  el.textContent = "";
  if (!lib.month) return;
  const head = document.createElement("div");
  head.className = "muted";
  head.textContent = lib.month + " - " + lib.days.length + " day(s) with footage";
  el.append(head);
  lib.days.forEach((d) => {
    const row = document.createElement("div");
    row.className = "row";
    const text = document.createElement("span");
    text.className = "muted";
    text.textContent = d.day + " - " + d.total + " video(s), " + d.vertical + "V/" + d.horizontal +
      "H, " + d.minutes + " min" + (d.total > 5 ? " - day-ready" : "");
    const btn = document.createElement("button");
    btn.textContent = "Day montage";
    btn.onclick = () => buildDate("day", d.day);
    row.append(btn, text);
    el.append(row);
  });
  const spread = document.createElement("div");
  spread.className = "row"; spread.style.marginTop = "8px";
  const build = document.createElement("button");
  build.className = "primary";
  build.textContent = "Spread across " + lib.month;
  build.onclick = () => buildDate("month");
  spread.append(build);
  el.append(spread);
}

async function buildDate(mode, day) {
  const [size, fit] = $("orient").value.split(":");
  const [width, height] = size.split("x").map(Number);
  const payload = {
    mode, roots: [$("libroot").value.trim() || $("path").value.trim()],
    date: day || null, month: lib.month || null,
    orientation: orient, split: $("split").checked,
    videos: Number($("videos").value), max_clips: Number($("maxclips").value),
    width, height, fit, per_source: Number($("persource").value),
    target: Number($("target").value) || null,
    music: $("music").value.trim(),
  };
  $("run").disabled = true;
  setState("starting...");
  const res = await fetch("/api/run", { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  const data = await res.json();
  if (!res.ok) {
    $("run").disabled = false;
    setState("error: " + (data.error || "could not start"));
    return;
  }
  poll();
}

renderSel();
checkEnv();
scan("");
poll();
</script>
</body></html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "montage-gui"

    def log_message(self, *args) -> None:  # keep the console for pipeline output
        pass

    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path == "/":
                return self._body(PAGE.encode(), "text/html; charset=utf-8")
            if url.path == "/api/list":
                query = parse_qs(url.query)
                deep = query.get("deep", ["1"])[0] != "0"
                return self._json(listing(query.get("path", [""])[0], deep,
                                          query.get("orientation", ["any"])[0]))
            if url.path == "/api/browse-folder":
                return self._json({"path": _pick_folder()})
            if url.path == "/api/library":
                query = parse_qs(url.query)
                return self._json(library_view(query.get("path", [""])[0],
                                               query.get("month", [None])[0],
                                               query.get("orientation", ["any"])[0]))
            if url.path == "/api/status":
                return self._json(JOB.snapshot())
            if url.path == "/api/browse":
                return self._json({"paths": _pick_videos()})
            if url.path.startswith("/output/"):
                return self._output(url.path.split("/", 2)[-1])
        except (ValueError, OSError) as exc:  # unreadable folders are a message, not a crash
            return self._json({"error": str(exc)}, 400)
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run":
            return self._json({"error": "not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if (payload.get("mode") or "files").lower() in ("day", "month"):
                jobs, music = date_config(payload)
            else:
                sources, cfg, music = job_config(payload)
                jobs = [{"sources": sources, "cfg": cfg, "out": OUT_DIR / "montage.mp4",
                         "timeline": OUT_DIR / "edl.json", "label": "selection"}]
        except (ValueError, OSError) as exc:
            return self._json({"error": str(exc)}, 400)
        if JOB.snapshot()["state"] == "running":
            return self._json({"error": "a build is already running"}, 409)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        JOB.start(jobs, music)
        self._json({"state": "running"})

    def _json(self, payload: dict, status: int = 200) -> None:
        self._body(json.dumps(payload).encode(), "application/json", status)

    def _body(self, data: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _output(self, name: str) -> None:
        path = (OUT_DIR / name).resolve()
        if path.parent != OUT_DIR.resolve() or not path.is_file():
            return self._json({"error": "not found"}, 404)
        self._body(path.read_bytes(), "video/mp4")


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
