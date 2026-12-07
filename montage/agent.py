"""The agent loop: analyze -> plan -> critique -> revise -> timeline -> render."""
from __future__ import annotations

import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import edl as edlmod
from . import probe, render as rendermod, score, segment, selection, signals
from .util import (Cancelled, bar_live, cache_root, check_cancel, json_dir,
                   key as hashkey, load, log, progress, save)

# Decoding is cpu-bound per file, so a few files at a time keeps every core busy without
# thrashing; results are reassembled in file order, so the plan does not change.
WORKERS = max(1, min(4, os.cpu_count() or 1))

DEFAULTS = {
    "target": 45.0, "min_dur": 2.0, "max_dur": 8.0, "per_source": 2, "tol": 0.2,
    "width": 1920, "height": 1080, "fps": 30, "fit": "pad", "arc": True,
    "chrono": False, "montages": 1,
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


def _windows_name(cache_key: str, manifest: dict) -> str:
    """One window slot per clip *and* scan setting.

    The name used to be the clip's key alone, so a build with another ``max_dur`` (8s here,
    12s there) rewrote the same file and neither setting could ever stay cached.
    """
    return f"{manifest['key']}.{cache_key[:8]}"


def _cached_windows(cache, manifest: dict, cache_key: str):
    """Saved windows for these settings, adopting an entry written before the slots.

    Older caches hold one file per clip -- ``cache/json/signals/<key>.json``, or
    ``cache/<key>/signals.json`` from before the folder moved -- and those are still read
    and then re-saved under the scoped name, so the next build looks in one place.
    """
    cdir = json_dir(cache) / "signals"
    name = _windows_name(cache_key, manifest)
    saved = (load(cdir, name)
             or load(cdir, manifest["key"])
             or load(cache_root(cache) / manifest["key"], "signals"))
    if not saved or saved.get("key") != cache_key:
        return None
    if not (cdir / f"{name}.json").exists():
        save(cdir, name, saved)
    return saved


def _trace(cache, manifest: dict, threshold: float) -> dict:
    """Scene cuts and the motion trace: the expensive decode, cached on its own terms.

    Its key holds only what changes those numbers -- the clip's content key, its duration
    and the scene threshold -- so a different ``max_dur``, ASR or laughter setting rebuilds
    windows from the trace instead of decoding the clip again.
    """
    tdir = json_dir(cache) / "traces"
    key = hashkey("t1", threshold, manifest["duration"])
    name = f"{manifest['key']}.{key[:8]}"
    saved = load(tdir, name)
    if saved and saved.get("key") == key:
        return saved
    cuts, gray = signals.scan(manifest["path"], threshold)
    trace = {"key": key, "cuts": cuts, "motion": signals.motion_trace(gray)}
    save(tdir, name, trace)
    return trace


def _cached_events(cache, manifest: dict, kind: str, key: str, compute) -> list[dict]:
    """Words or laughter events for one clip, cached like the decode.

    Whisper and the laughter model are the slowest optional steps and neither depends on the
    window settings, so their events are kept per clip and reused by later builds. A model that
    is not installed answers ``None`` and caches nothing, so installing it later still works.
    """
    folder = json_dir(cache) / kind
    name = f"{manifest['key']}.{key[:8]}"
    saved = load(folder, name)
    if saved and saved.get("key") == key:
        return saved["items"]
    items = compute()
    if items is None:
        return []
    save(folder, name, {"key": key, "items": items})
    return items


def cached_windows(path, cache=None, use_asr: bool = False, use_laugh: bool = False,
                   threshold: float = 0.25, window_max: float = 8.0) -> list[dict] | None:
    """The windows this cache already holds for one file, or ``None`` -- no probe, no decode.

    A build asks this for each candidate file, so it reads the saved probe manifest rather
    than calling :func:`probe.probe`, and only answers when the saved windows were cut with
    exactly these scan settings (they are the key, see :func:`_windows_name`).
    """
    manifest = probe.saved(path, cache)
    if not manifest:
        return None
    cache_key = hashkey("v2", use_asr, use_laugh, threshold, window_max,
                        manifest["duration"])
    saved = _cached_windows(cache, manifest, cache_key)
    return saved["windows"] if saved else None


def _analyze_file(path, cache, use_asr, use_laugh, threshold,
                  window_max) -> tuple[list[dict], dict, bool]:
    """One file: probe, reuse its scans -- or decode once, score, and cache both halves.

    The flag says whether the windows came from the cache, so a build that reuses every
    clip can say so instead of looking like it decoded the whole library again.
    """
    check_cancel()
    manifest = probe.probe(path, cache)
    cache_key = hashkey("v2", use_asr, use_laugh, threshold, window_max,
                        manifest["duration"])
    cached = _cached_windows(cache, manifest, cache_key)
    if cached:
        return cached["windows"], cached.get("words") or {}, True
    trace = _trace(cache, manifest, threshold)
    wins = segment.windows(manifest, threshold=threshold, max_dur=window_max,
                           cuts=trace["cuts"])
    words = (_cached_events(cache, manifest, "asr", hashkey("asr1", signals.ASR_MODEL),
                            lambda: signals.transcribe(manifest["path"]))
             if use_asr else [])
    laughs = (_cached_events(cache, manifest, "laugh", hashkey("laugh1", signals.LAUGH_THRESHOLD),
                             lambda: signals.laugh_events(manifest["path"]))
              if use_laugh and manifest["has_audio"] else [])
    wins, file_words = signals.collect(manifest, wins, words=words, laughs=laughs,
                                       motion=trace["motion"])
    save(json_dir(cache) / "signals", _windows_name(cache_key, manifest),
         {"key": cache_key, "windows": wins, "words": {manifest["path"]: file_words}})
    return wins, ({manifest["path"]: file_words} if file_words else {}), False


def analyze(sources, cache=None, use_asr: bool = False, use_laugh: bool = False,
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
    total, done, reused = len(files), 0, 0
    done_lock = threading.Lock()

    def one(path: Path):
        """Analyze one file, then report ``x/y``, its full path, and cache or decode."""
        nonlocal done, reused
        wins, file_words, cached = _analyze_file(path, *args)
        with done_lock:
            done += 1
            step = done
            reused += cached
        # a terminal gets the bar; anywhere else, and always in the GUI's pane, a line
        progress(step, total, path.name)
        log(f"{'cached' if cached else 'scanned'} {step}/{total}: {path}",
            echo=not bar_live())
        return wins, file_words

    with ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(one, files))

    windows, words = [], {}
    for wins, file_words in results:
        windows.extend(wins)
        words.update(file_words)

    log(f"{len(windows)} candidate windows from {len(files)} file(s) "
        f"({reused} cached, {total - reused} decoded)")
    return windows, words


def plan(windows: list[dict], cfg: dict) -> list[dict]:
    scored = score.score_windows(windows)
    clips = selection.select(scored, cfg["target"], cfg["min_dur"], cfg["max_dur"],
                             cfg["per_source"], cfg["tol"],
                             strict_window=bool(cfg.get("strict_window")))
    if cfg.get("chrono"):  # a date build is put in capture order in run(), not by arc
        return clips
    return selection.order_arc(clips) if cfg["arc"] else clips


def critique(clips: list[dict], target: float) -> list[str]:
    """Self-check the proposal; a short result is what drives the revision pass."""
    if not clips:
        return ["no clips selected"]
    total = sum(clip["dur"] for clip in clips)
    return [f"short: {total:.1f}s vs {target:.0f}s target"] if total < target * 0.8 else []


def _fill(wins: list[dict], cfg: dict) -> tuple[list[dict], list[str]]:
    """Plan a cut and revise it until the duration budget is met or limits run out."""
    clips = plan(wins, cfg)
    notes = critique(clips, cfg["target"])
    log(f"{len(clips)} clips, {sum(c['dur'] for c in clips):.1f}s"
        f"{'; notes: ' + ', '.join(notes) if notes else ''}")
    for _ in range(2):  # revise: allow more, shorter clips so the budget can be filled
        if not any(note.startswith("short") for note in notes):
            break
        cfg["per_source"] += 1
        cfg["max_dur"] = max(cfg["min_dur"], cfg["max_dur"] - 2.0)
        clips = plan(wins, cfg)
        notes = critique(clips, cfg["target"])
        log(f"revised: {len(clips)} clips, {sum(c['dur'] for c in clips):.1f}s")
    return clips, notes


def _round_path(path, index: int, total: int) -> Path:
    """``out.mp4`` for one montage; ``out_1.mp4`` / ``out_1.edl.json`` for several."""
    path = Path(path)
    if total <= 1:
        return path
    name = path.name
    tail = ".edl.json" if name.lower().endswith(".edl.json") else path.suffix
    return path.with_name(f"{name[:len(name) - len(tail)]}_{index + 1}{tail}")


def run(sources, cfg: dict | None = None, goal: str | None = None,
        out="montage.mp4", timeline="edl.json", music: dict | None = None,
        cache=None, use_asr: bool = False, use_laugh: bool = False,
        do_render: bool = True) -> dict:
    """Analyze, then cut one montage -- or several, each from the next scoring level."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if goal:
        cfg.update(parse_goal(goal))
    log(f"speech {'on' if use_asr else 'off'}, laughter {'on' if use_laugh else 'off'}")
    started = time.time()
    targets = [str(s) for s in _targets(sources)]

    check_cancel()
    # ``window_max`` is separate from the clip length so a cut can take six seconds out of
    # windows scanned at eight, which is the slot the ordinary builds already filled.
    window_max = float(cfg.get("window_max") or min(12.0, max(4.0, cfg["max_dur"])))
    windows, words = analyze(targets, cache, use_asr, use_laugh, window_max=window_max)
    check_cancel()
    rounds = max(1, min(6, int(cfg.get("montages") or 1)))
    # Score once, so every montage ranks clips on the same scale.
    remaining = score.score_windows(windows)

    parts: list[dict] = []
    for index in range(rounds):
        check_cancel()
        round_cfg = dict(cfg)  # revising one cut must not loosen the next one
        clips, notes = _fill(remaining, round_cfg)
        if not clips and index:
            log(f"montage {index + 1}: every clip has been used, stopping at {index}")
            break
        if words:
            clips = selection.snap_words(clips, words)
        if round_cfg.get("chrono"):
            clips = selection.order_chrono(clips, targets)

        edl = edlmod.build(clips, round_cfg["target"], music,
                           render_opts={k: round_cfg[k]
                                        for k in ("width", "height", "fps", "fit")},
                           meta={"goal": goal, "sources": targets, "notes": notes,
                                 "montage": index + 1, "of": rounds})
        path = edlmod.save(edl, _round_path(timeline, index, rounds))
        log(f"timeline -> {path} ({edlmod.duration(edl):.1f}s)"
            + (f" [montage {index + 1}/{rounds}]" if rounds > 1 else ""))
        output = (rendermod.render(edl, _round_path(out, index, rounds), cache=cache)
                  if do_render else None)
        parts.append({
            "montage": index + 1,
            "clips": len(edl["clips"]),
            "duration": edlmod.duration(edl),
            "target": round_cfg["target"],
            "notes": notes,
            "sources": sorted({c["src"] for c in edl["clips"]}),
            "edl": str(path),
            "output": str(output) if output else None,
        })
        remaining = selection.exclude_used(remaining, clips)
        check_cancel()

    if len(parts) < rounds:
        log(f"only {len(parts)} of {rounds} montage(s): no unused windows left")
    first = parts[0]
    return {
        "windows": len(windows),
        "clips": first["clips"],
        "duration": first["duration"],
        "target": first["target"],
        "notes": first["notes"],
        "sources": first["sources"],
        "edl": first["edl"],
        "output": first["output"],
        "parts": parts,
        "montages": len(parts),
        "requested": rounds,
        "seconds": round(time.time() - started, 1),
    }
