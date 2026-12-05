"""The agent loop: analyze -> plan -> critique -> revise -> timeline -> render."""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import edl as edlmod
from . import probe, render as rendermod, score, segment, selection, signals
from .util import key as hashkey, load, log, save

# Decoding is cpu-bound per file, so a few files at a time keeps every core busy without
# thrashing; results are reassembled in file order, so the plan does not change.
WORKERS = max(1, min(4, os.cpu_count() or 1))

DEFAULTS = {
    "target": 45.0, "min_dur": 2.0, "max_dur": 8.0, "per_source": 2, "tol": 0.2,
    "width": 1920, "height": 1080, "fps": 30, "fit": "pad", "arc": True,
}


def parse_goal(goal: str) -> dict:
    """Pull duration and orientation out of a plain-English goal."""
    text = goal.lower()
    cfg: dict = {}
    minutes = re.search(r"(\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes)\b", text)
    seconds = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", text)
    if minutes:
        cfg["target"] = float(minutes.group(1)) * 60
    elif seconds:
        cfg["target"] = float(seconds.group(1))
    if re.search(r"vertical|reel|shorts|tiktok|9:16|portrait", text):
        cfg.update(width=1080, height=1920, fit="fill")
    elif re.search(r"square|1:1", text):
        cfg.update(width=1080, height=1080, fit="fill")
    elif re.search(r"wide|horizontal|16:9|landscape", text):
        cfg.update(width=1920, height=1080)
    return cfg


def _targets(sources) -> list:
    return [sources] if isinstance(sources, (str, Path)) else list(sources)


def _analyze_file(path, cache, use_asr, use_laugh, threshold,
                  window_max) -> tuple[str, list[dict], dict]:
    """One file: probe, decode once for cuts and motion, score -- or reuse its cache."""
    manifest = probe.probe(path)
    cdir = Path(cache) / manifest["key"]
    cache_key = hashkey("v2", use_asr, use_laugh, threshold, window_max,
                        manifest["duration"])
    cached = load(cdir, "signals")
    if cached and cached.get("key") == cache_key:
        log(f"cached signals for {path.name}")
        return manifest["path"], cached["windows"], cached.get("words") or {}
    cuts, gray = signals.scan(manifest["path"], threshold)
    wins = segment.windows(manifest, threshold=threshold, max_dur=window_max, cuts=cuts)
    wins, file_words = signals.collect(manifest, wins, use_asr=use_asr, use_laugh=use_laugh,
                                       gray=gray)
    save(cdir, "signals", {"key": cache_key, "windows": wins,
                           "words": {manifest["path"]: file_words}})
    return (manifest["path"], wins,
            {manifest["path"]: file_words} if file_words else {})


def analyze(sources, cache="cache", use_asr: bool = False, use_laugh: bool = False,
            threshold: float = 0.25, window_max: float = 8.0,
            workers: int | None = None) -> tuple[list[dict], dict]:
    """Probe + segment + signal every source, cached per file content key.

    Each file is decoded once (see ``signals.scan``) and a few files are analyzed at a
    time. Results are reassembled in the same sorted file order as the serial walk, so the
    window list, its tie-breaks and the clips finally selected are unchanged.
    """
    files = sorted({p for target in _targets(sources) for p in probe.list_media(target)},
                   key=str)
    if not files:
        raise FileNotFoundError(f"no video files found in {sources}")

    count = max(1, min(int(workers or WORKERS), len(files)))
    args = (cache, use_asr, use_laugh, threshold, window_max)
    if count == 1:
        results = [_analyze_file(path, *args) for path in files]
    else:
        with ThreadPoolExecutor(max_workers=count) as pool:
            results = list(pool.map(lambda path: _analyze_file(path, *args), files))

    windows, words = [], {}
    for _, wins, file_words in results:
        windows.extend(wins)
        words.update(file_words)

    log(f"{len(windows)} candidate windows from {len(files)} file(s)")
    return windows, words


def plan(windows: list[dict], cfg: dict) -> list[dict]:
    scored = score.score_windows(windows)
    clips = selection.select(scored, cfg["target"], cfg["min_dur"], cfg["max_dur"],
                             cfg["per_source"], cfg["tol"])
    return selection.order_arc(clips) if cfg["arc"] else clips


def critique(clips: list[dict], target: float) -> list[str]:
    """Self-check the proposal; a short result is what drives the revision pass."""
    if not clips:
        return ["no clips selected"]
    total = sum(clip["dur"] for clip in clips)
    return [f"short: {total:.1f}s vs {target:.0f}s target"] if total < target * 0.8 else []


def run(sources, cfg: dict | None = None, goal: str | None = None,
        out="montage.mp4", timeline="edl.json", music: dict | None = None,
        cache="cache", use_asr: bool = False, use_laugh: bool = False,
        do_render: bool = True) -> dict:
    cfg = {**DEFAULTS, **(cfg or {})}
    if goal:
        cfg.update(parse_goal(goal))
    started = time.time()
    targets = [str(s) for s in _targets(sources)]

    window_max = min(12.0, max(4.0, cfg["max_dur"]))
    windows, words = analyze(targets, cache, use_asr, use_laugh, window_max=window_max)
    clips = plan(windows, cfg)
    notes = critique(clips, cfg["target"])
    log(f"{len(clips)} clips, {sum(c['dur'] for c in clips):.1f}s"
        f"{'; notes: ' + ', '.join(notes) if notes else ''}")

    for _ in range(2):  # revise: allow more, shorter clips so the budget can be filled
        if not any(note.startswith("short") for note in notes):
            break
        cfg["per_source"] += 1
        cfg["max_dur"] = max(cfg["min_dur"], cfg["max_dur"] - 2.0)
        clips = plan(windows, cfg)
        notes = critique(clips, cfg["target"])
        log(f"revised: {len(clips)} clips, {sum(c['dur'] for c in clips):.1f}s")

    if words:
        clips = selection.snap_words(clips, words)

    edl = edlmod.build(clips, cfg["target"], music,
                       render_opts={k: cfg[k] for k in ("width", "height", "fps", "fit")},
                       meta={"goal": goal, "sources": targets, "notes": notes})

    path = edlmod.save(edl, timeline)
    log(f"timeline -> {path} ({edlmod.duration(edl):.1f}s)")
    output = rendermod.render(edl, out) if do_render else None
    return {
        "windows": len(windows),
        "clips": len(edl["clips"]),
        "duration": edlmod.duration(edl),
        "target": cfg["target"],
        "notes": notes,
        "sources": sorted({c["src"] for c in edl["clips"]}),
        "edl": str(path),
        "output": str(output) if output else None,
        "seconds": round(time.time() - started, 1),
    }
