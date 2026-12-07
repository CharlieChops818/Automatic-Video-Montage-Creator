"""Choosing files, not windows: one day's footage, or a spread across one month or several.

Both modes return library entries; ``agent.run()`` then decides which seconds inside those
files make the cut, so `selection.py` and its budget keep working unchanged.
"""
from __future__ import annotations

import random
from pathlib import Path

from . import library
from .util import log

MIN_MONTH_VIDEOS = 5
WARN_ABOVE = 15  # past this, say what each extra file costs; it is not a limit
SECONDS_PER_VIDEO = 5.0

# A random montage: ten files drawn from those already scanned, six seconds from each. The
# windows come from the cache slot every ordinary build fills (scanned up to eight seconds).
RANDOM_VIDEOS = 10
RANDOM_CLIP_SECONDS = 6.0
RANDOM_WINDOW = 8.0


def shape_for(orientation: str) -> dict:
    """Render defaults that match the footage being cut: vertical reels, wide recaps."""
    if orientation == "vertical":
        return {"width": 1080, "height": 1920, "fit": "fill"}
    return {"width": 1920, "height": 1080, "fit": "pad"}


def _hour_spread(items: list[dict], count: int,
                 rng: random.Random | None = None) -> list[dict]:
    """Round-robin over capture hours, so picks come from across a day, not one burst."""
    buckets: dict[int | None, list[dict]] = {}
    for entry in sorted(items, key=lambda e: (e.get("time") or "", e["name"])):
        buckets.setdefault(entry.get("hour"), []).append(entry)
    hours = sorted(buckets, key=lambda h: (h is None, h or 0))
    if rng is not None and len(hours) > 1:
        start = rng.randrange(len(hours))
        hours = hours[start:] + hours[:start]
    picks: list[dict] = []
    while len(picks) < count and hours:
        for hour in list(hours):
            if len(picks) >= count:
                break
            group = buckets[hour]
            if group:
                picks.append(group.pop(0))
            if not group:
                hours.remove(hour)
    return picks


def day_picks(entries: list[dict], day: str, max_clips: int = 10,
              orientation: str = "any", force: bool = False,
              seed: int = 0) -> list[dict]:
    """Clips from one day, spread over its hours; refuses a thin day unless forced."""
    day = library.parse_day(day)
    pool = [e for e in entries if e["day"] == day and library.matches(e, orientation)]
    label = day if orientation in (None, "", "any") else f"{day} ({orientation})"
    if not pool:
        raise ValueError(f"no videos on {label}")
    if len(pool) < library.DAY_READY and not force:
        raise ValueError(f"{label} has {len(pool)} video(s); day mode wants at least "
                         f"{library.DAY_READY} - pass --force to build anyway")
    count = min(max(1, int(max_clips)), len(pool))
    picks = _hour_spread(pool, count, random.Random(seed))
    return sorted(picks, key=lambda e: (e["time"], e["name"]))


def month_spread(entries: list[dict], months, videos: int | None = None,
                 orientation: str = "any", seed: int = 0) -> list[dict]:
    """Picks for a recap across a month, or several: the whole pool unless a count narrows it.

    Every file in the ticked months is a candidate, and availability is the only cap: the
    duration target then decides how many clips the cut uses, so a longer montage can draw its
    best moments from anywhere in those months instead of from a hand-picked handful. `videos`
    is therefore a ceiling, not a required count -- leave it out (None) for the pool, or name a
    smaller number to narrow a short recap. None is the only way to say "all files": 0 is a
    count like any other and falls foul of the minimum below. Past what the days hold it returns
    every file, and the caller reports the count it actually got.

    The 5-video floor belongs to the footage, not to the count: a month or orientation holding
    fewer files is refused whether or not a number was named, so leaving the box blank cannot
    turn a 2-clip month into a "spread".
    """
    wanted = library.parse_months(months)
    days: dict[str, list[dict]] = {}
    for month in wanted:
        days.update(library.by_day(entries, month, orientation))
    label = " + ".join(wanted)
    if orientation not in (None, "", "any"):
        label = f"{label} ({orientation})"
    if not days:
        raise ValueError(f"no videos in {label}")
    pool = sum(len(items) for items in days.values())
    if pool < MIN_MONTH_VIDEOS:  # the floor is the footage's, with or without a count
        raise ValueError(f"a month recap wants at least {MIN_MONTH_VIDEOS} videos; "
                         f"{label} holds {pool}")
    if videos is None:  # the whole pool: how many exist is the cap
        if pool > WARN_ABOVE:  # the files that will be scanned, not a number asked for
            log(f"{pool} files in the pool: every extra file costs a full signals pass")
        return sorted((entry for day in sorted(days) for entry in days[day]),
                      key=lambda e: (e["day"], e["time"], e["name"]))
    videos = int(videos)
    if videos < MIN_MONTH_VIDEOS:  # said back as given: 0 and -3 are counts, not "all"
        raise ValueError(f"a month recap wants at least {MIN_MONTH_VIDEOS} videos, "
                         f"not {videos}")
    rng = random.Random(seed)
    picks: list[dict] = []
    for day, take in _quota(sorted(days), days, videos).items():
        picks.extend(_hour_spread(days[day], take, rng))
    if len(picks) > WARN_ABOVE:  # what was drawn, which is less when the disk is thin
        log(f"{len(picks)} files: every extra file costs a full signals pass")
    return sorted(picks, key=lambda e: (e["day"], e["time"], e["name"]))


def _quota(order: list[str], days: dict[str, list[dict]], videos: int) -> dict[str, int]:
    """Picks per shooting day: one each first, then the rest to the heaviest days."""
    if videos <= len(order):
        return {day: 1 for day in _spread_days(order, days, videos)}
    quota = {day: 1 for day in order}
    left = videos - len(order)
    ranked = sorted(order, key=lambda d: (-len(days[d]), d))
    while left > 0:
        moved = False
        for day in ranked:
            if left == 0:
                break
            if quota[day] < len(days[day]):
                quota[day] += 1
                left -= 1
                moved = True
        if not moved:  # fewer clips on the disk than asked for
            break
    return quota


def _spread_days(order: list[str], days: dict[str, list[dict]], count: int) -> list[str]:
    """`count` days spaced across the month, preferring a heavier neighbour over a thin day."""
    if count >= len(order):
        return list(order)
    if count == 1:
        picks = [order[len(order) // 2]]
    else:
        span = (len(order) - 1) / (count - 1)
        picks = [order[round(i * span)] for i in range(count)]
    chosen = sorted(set(picks), key=picks.index)
    for index, day in enumerate(list(chosen)):
        position = order.index(day)
        for neighbour in (position - 1, position + 1):
            if not 0 <= neighbour < len(order):
                continue
            other = order[neighbour]
            if other in chosen:
                continue
            if len(days[other]) > len(days[day]):
                chosen[index] = other
                break
    for day in order:  # a swap can collapse two picks onto one day; refill
        if len(chosen) >= count:
            break
        if day not in chosen:
            chosen.append(day)
    return chosen[:count]


def counts(picks: list[dict]) -> dict:
    return {
        "picks": len(picks),
        "days": len({p["day"] for p in picks}),
        "vertical": sum(1 for p in picks if p["orientation"] == "vertical"),
        "horizontal": sum(1 for p in picks if p["orientation"] != "vertical"),
    }


def plan_lines(picks: list[dict]) -> list[str]:
    """Readable, day-grouped listing of a plan (CLI output and dry runs)."""
    lines: list[str] = []
    day = None
    for entry in picks:
        if entry["day"] != day:
            day = entry["day"]
            lines.append(f"  {day}")
        kind = entry["orientation"][:4]
        lines.append(f"    {entry['time']}  {kind:<4}  {Path(entry['path']).name}")
    return lines
