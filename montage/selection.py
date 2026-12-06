"""Budget/diversity constrained selection and arc ordering."""
from __future__ import annotations

import os


def _overlaps(a: dict, b: dict) -> bool:
    return a["src"] == b["src"] and a["in"] < b["out"] and b["in"] < a["out"]


def select(wins: list[dict], target: float = 45.0, min_dur: float = 2.0,
           max_dur: float = 8.0, per_source: int = 2, tol: float = 0.2,
           strict_window: bool = False) -> list[dict]:
    """Greedy by score density under duration, per-source and overlap constraints.

    ``strict_window`` keeps every cut inside the scan window it came from: the trim is only
    ever shortened, never lengthened past ``win["end"]``, and a window too short for
    ``min_dur`` is left out instead of being cut beyond its own end. A build that reuses
    windows it did not choose (the random montage) needs this; a normal build scans at the
    clip length it wants, so the default stays as it was.
    """
    cands = []
    for win in wins:
        dur = min(max(win["dur"], min_dur), max_dur)
        start = win["start"] + max(0.0, (win["dur"] - dur) / 2.0)  # centre the trim
        if strict_window:
            dur = min(dur, win["end"] - win["start"])
            if dur < min_dur - 1e-6:  # this window cannot hold a clip of that length
                continue
            start = round(start, 3)
            out = min(round(start + dur, 3), win["end"])
            dur = round(out - start, 3)
        else:
            out = round(start + dur, 3)
        cands.append({**win,
                      "in": round(start, 3),
                      "out": out,
                      "dur": round(dur, 3),
                      "density": win["score"] / max(dur, 1e-6)})
    cands.sort(key=lambda c: (c["density"], c["score"]), reverse=True)

    chosen: list[dict] = []
    counts: dict[str, int] = {}
    total = 0.0
    for cand in cands:
        if total + cand["dur"] > target * (1 + tol):
            continue
        if counts.get(cand["src"], 0) >= per_source:
            continue
        if any(_overlaps(cand, other) for other in chosen):
            continue
        chosen.append(cand)
        counts[cand["src"]] = counts.get(cand["src"], 0) + 1
        total += cand["dur"]
        if total >= target * (1 - tol / 2):
            break
    return chosen


def exclude_used(wins: list[dict], clips: list[dict]) -> list[dict]:
    """Drop windows already covered by a chosen clip.

    What survives is the next scoring level: a second montage from these windows never
    repeats footage the first one used.
    """
    used: dict[str, list[tuple[float, float]]] = {}
    for clip in clips:
        used.setdefault(clip["src"], []).append((clip["in"], clip["out"]))
    keep = []
    for win in wins:
        spans = used.get(win["src"], ())
        if any(win["start"] < out and start < win["end"] for start, out in spans):
            continue
        keep.append(win)
    return keep


def order_arc(clips: list[dict]) -> list[dict]:
    """Low -> high energy with the peak at roughly 65%: build, peak, callback."""
    if len(clips) < 3:
        return sorted(clips, key=lambda c: c["score"])
    ranked = sorted(clips, key=lambda c: c["score"])
    peak = ranked.pop()
    ranked.insert(min(len(ranked), int(len(ranked) * 0.65)), peak)
    return ranked


def order_chrono(clips: list[dict], sources: list[str]) -> list[dict]:
    """Oldest source first, then the earliest moment inside it.

    A date build hands its sources over in capture order, so this is the order the day --
    or the month's days -- was shot in. A clip whose source is not in the list sorts last
    rather than being dropped.
    """
    rank = {os.path.normcase(str(src)): index for index, src in enumerate(sources)}
    last = len(rank)
    return sorted(clips, key=lambda c: (rank.get(os.path.normcase(str(c["src"])), last),
                                        c["in"]))


def snap_words(clips: list[dict], words_by_src: dict[str, list[dict]],
               lead: float = 0.8, tail: float = 1.2) -> list[dict]:
    """Push cut points out to word boundaries so speech isn't sliced."""
    for clip in clips:
        words = words_by_src.get(clip["src"], [])
        for word in words:
            if word["start"] < clip["in"] < word["end"] and clip["in"] - word["start"] <= lead:
                clip["in"] = max(0.0, word["start"] - 0.05)
                break
        for word in words:
            if word["start"] < clip["out"] < word["end"] and word["end"] - clip["out"] <= tail:
                clip["out"] = word["end"] + 0.1
                break
        clip["dur"] = round(clip["out"] - clip["in"], 3)
    return clips
