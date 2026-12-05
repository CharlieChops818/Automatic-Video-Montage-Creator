"""Local browser GUI: python -m montage gui."""
from __future__ import annotations

import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import agent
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


def listing(path: str | None, deep: bool = True) -> dict:
    """Subfolders plus video files only: the scan behind the picker."""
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
               "size": _size(p)} for p in files[:MAX_LIST]]
    return {"path": str(target), "parent": str(target.parent), "dirs": dirs,
            "videos": videos, "deep": deep}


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


class Job:
    """One build at a time, with the pipeline's log lines streamed to the page."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = "idle"
        self.lines: list[str] = []
        self.report: dict | None = None
        self.error: str | None = None
        self.output: str | None = None

    def start(self, sources: list[str], cfg: dict, music: str | None) -> None:
        with self.lock:
            self.state, self.lines = "running", []
            self.report = self.error = self.output = None
        threading.Thread(target=self._work, args=(sources, cfg, music), daemon=True).start()

    def _work(self, sources: list[str], cfg: dict, music: str | None) -> None:
        try:
            report = agent.run(
                sources, cfg=cfg, out=OUT_DIR / "montage.mp4", timeline=OUT_DIR / "edl.json",
                music={"file": music, "offset": 0.0, "volume": 0.45} if music else None)
            with self.lock:
                self.report = report
                self.output = Path(report["output"]).name if report["output"] else None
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
            output = self.output
            if output and (OUT_DIR / output).exists():
                output = f"/output/{output}?v={int((OUT_DIR / output).stat().st_mtime)}"
            return {"state": self.state, "lines": self.lines[-200:], "report": self.report,
                    "error": self.error, "output": output,
                    "missing": [b for b in BINARIES if not have(b)]}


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
    <label class="muted"><input id="deep" type="checkbox" checked onchange="scan()"> include subfolders</label>
    <span id="scaninfo" class="muted"></span>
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
    <label>seconds <input id="target" type="number" value="45" min="2" step="1" style="width:76px"></label>
    <label>per file <input id="persource" type="number" value="2" min="1" max="10" style="width:56px"></label>
    <label>clip min <input id="mindur" type="number" value="2" min="0.5" step="0.5" style="width:66px"></label>
    <label>clip max <input id="maxdur" type="number" value="8" min="1" step="0.5" style="width:66px"></label>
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
</div>

<script>
const $ = (id) => document.getElementById(id);
const sel = new Map();
let cur = { path: "", parent: "", dirs: [], videos: [], deep: true };
const mb = (n) => (n / 1048576).toFixed(1) + " MB";
const setState = (t) => { $("state").textContent = t; };

async function scan(target) {
  const path = target ?? $("path").value;
  const deep = $("deep").checked ? "1" : "0";
  const res = await fetch("/api/list?path=" + encodeURIComponent(path) + "&deep=" + deep);
  const data = await res.json();
  if (!res.ok) { $("scaninfo").textContent = data.error || "scan failed"; return; }
  cur = data;
  $("path").value = data.path;
  $("scaninfo").textContent = data.videos.length + " video file(s)";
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
    size.className = "muted"; size.textContent = mb(v.size);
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
  cur.videos.forEach((v) => sel.set(v.path, v.rel));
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
                return self._json(listing(query.get("path", [""])[0], deep))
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
            sources, cfg, music = job_config(payload)
        except (ValueError, OSError) as exc:
            return self._json({"error": str(exc)}, 400)
        if JOB.snapshot()["state"] == "running":
            return self._json({"error": "a build is already running"}, 409)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        JOB.start(sources, cfg, music)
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
