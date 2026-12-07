"""Command line: python -m montage <command>."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import agent, edl as edlmod, library, pick, render as rendermod, score
from .util import JSON_DIR, VIDEO_DIR, MontageError, guard_output, log


def _sources(args) -> list[Path]:
    """The files a build draws from.

    Folders are read the way day and month read them, so LRV proxies, ``local_*_720p``
    downloads, ``dji_export_*`` re-exports, ``.trashed-*`` files and ``Thumb`` folders
    stay out of the cut. A file named on the command line is always used: if you point
    at one clip deliberately, it is yours.
    """
    scan = library.Library(cache=args.cache)
    found: list[Path] = []
    for source in args.sources:
        path = Path(source)
        found.extend([path] if path.is_file() else scan.files([source]))
    return list(dict.fromkeys(found))


def _run(args) -> int:
    cfg = {"target": args.target, "per_source": args.per_source,
           "min_dur": args.min_dur, "max_dur": args.max_dur,
           "montages": args.montages}
    music = None
    if args.music:
        music = {"file": str(Path(args.music)), "offset": args.music_offset, "volume": 0.45}
    sources = _sources(args)
    if not sources:
        raise ValueError(f"nothing left in {', '.join(args.sources)}: every file is excluded")
    label = library.span_of(sources, cache=args.cache) or "montage"
    out = Path(args.out) if args.out else VIDEO_DIR / f"{label}_montage.mp4"
    timeline = Path(args.edl) if args.edl else JSON_DIR / f"{out.stem}.edl.json"
    report = agent.run(sources, cfg=cfg, goal=args.goal, out=out,
                       timeline=timeline, music=music, cache=args.cache,
                       use_asr=args.asr, use_laugh=args.laugh,
                       do_render=not args.no_render)
    print(json.dumps(report, indent=1))
    return 0


def _analyze(args) -> int:
    windows, words = agent.analyze(args.sources, args.cache, args.asr, args.laugh)
    windows = score.score_windows(windows)
    out = guard_output(Path(args.out) if args.out else JSON_DIR / "windows.json",
                       args.sources)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"windows": windows, "words": words}, indent=1))
    print(f"{len(windows)} windows -> {out}")
    return 0


def _render(args) -> int:
    edl = edlmod.load(args.edl)
    edlmod.validate(edl)
    print(rendermod.render(edl, args.out))
    return 0


def _gui(args) -> int:
    from .gui import serve

    serve(args.host, args.port, not args.no_browser)
    return 0


# ------------------------------------------------------------------ date aware flows


def _library_flags(parser) -> None:
    parser.add_argument("--cache", default=None,
                        help="cache root (default: the project's cache, or $MONTAGE_CACHE)")
    parser.add_argument("--orientation", default="any", choices=list(library.ORIENTATIONS),
                        help="vertical or horizontal footage only (default: any)")
    parser.add_argument("--include-exports", action="store_true", dest="include_exports",
                        help="keep dji_export_* re-exports")
    parser.add_argument("--include-lowres", action="store_true", dest="include_lowres",
                        help="keep local_*_720p social downloads")
    parser.add_argument("--skip", action="append", default=[], metavar="GLOB",
                        help="filename glob to leave out (repeatable)")


def _entries(args) -> list[dict]:
    found = library.Library(cache=args.cache, include_exports=args.include_exports,
                            include_lowres=args.include_lowres,
                            skips=tuple(args.skip)).entries(args.roots)
    if not found:
        raise ValueError(f"no videos found in {', '.join(args.roots)}")
    return found


def _print_plan(picks: list[dict]) -> None:
    tally = pick.counts(picks)
    print(f"plan: {tally['picks']} file(s) over {tally['days']} day(s), "
          f"{tally['vertical']} vertical / {tally['horizontal']} horizontal")
    for line in pick.plan_lines(picks):
        print(line)


def _build(picks: list[dict], cfg: dict, args, out: Path) -> dict:
    if getattr(args, "edl", None):
        timeline = Path(args.edl)
    elif getattr(args, "out", None):  # an explicit output keeps its timeline beside it
        timeline = out.with_suffix(".edl.json")
    else:
        timeline = JSON_DIR / f"{out.stem}.edl.json"
    music = None
    if getattr(args, "music", None):
        music = {"file": str(Path(args.music)), "offset": args.music_offset, "volume": 0.45}
    log(f"{len(picks)} file(s) -> {out}")
    report = agent.run([p["path"] for p in picks], cfg=cfg, out=out, timeline=timeline,
                       music=music, cache=args.cache, do_render=not args.dry_run)
    print(json.dumps(report, indent=1))
    return report


def _library(args) -> int:
    entries = _entries(args)
    month = library.parse_month(args.month) if args.month else None
    table = library.census(entries, month=month, orientation=args.orientation)
    if not table:
        log(f"no videos for {args.month}" if month else "no videos found")
        return 1
    print(f"{'month':<8} {'days':>4} {'videos':>6} {'vert':>5} {'horiz':>5}")
    for name, days in sorted(table.items()):
        print(f"{name:<8} {len(days):>4} {sum(d['total'] for d in days.values()):>6} "
              f"{sum(d['vertical'] for d in days.values()):>5} "
              f"{sum(d['horizontal'] + d['square'] for d in days.values()):>5}")
        for day, row in sorted(days.items()):
            ready = "*" if library.day_ready(row["total"]) else " "
            print(f"  {ready} {day} {row['total']:>5} videos  {row['vertical']:>4} vert  "
                  f"{row['horizontal'] + row['square']:>4} horiz  {row['duration'] / 60:>6.1f} min")
    sources = library.dates_summary(entries)
    print("\ndates from: " + ", ".join(f"{k} {v}" for k, v in sorted(sources.items())))
    print(f"* = at least {library.DAY_READY} videos, ready for day mode")
    return 0


def _day(args) -> int:
    entries = _entries(args)
    picks = pick.day_picks(entries, args.date, max_clips=args.max_clips,
                           orientation=args.orientation, force=args.force)
    _print_plan(picks)
    cfg = {"target": args.target or len(picks) * pick.SECONDS_PER_VIDEO,
           "per_source": args.per_source, "montages": args.montages,
           "chrono": True, **pick.shape_for(args.orientation)}
    label = library.span(p["day"] for p in picks) or library.parse_day(args.date)
    out = Path(args.out) if args.out else VIDEO_DIR / f"{label}_day.mp4"
    _build(picks, cfg, args, out)
    return 0


def _month(args) -> int:
    entries = _entries(args)
    month = library.parse_month(args.month)
    orientations = ["vertical", "horizontal"] if args.split_orientation else [args.orientation]
    made = 0
    for orientation in orientations:
        try:
            picks = pick.month_spread(entries, month, videos=args.videos, orientation=orientation)
        except ValueError as exc:
            if not args.split_orientation:
                raise
            log(f"{orientation}: {exc}")
            continue
        _print_plan(picks)
        cfg = {"target": args.target or len(picks) * pick.SECONDS_PER_VIDEO,
               "per_source": args.per_source, "montages": args.montages,
               "chrono": True, **pick.shape_for(orientation)}
        if args.out and not args.split_orientation:
            out = Path(args.out)
        else:
            suffix = orientation if args.split_orientation else "spread"
            label = library.span(p["day"] for p in picks) or month
            out = VIDEO_DIR / f"{label}_{suffix}.mp4"
        _build(picks, cfg, args, out)
        made += 1
    if not made:
        raise ValueError(f"nothing to build for {month}")
    return 0


def _music_flags(parser) -> None:
    parser.add_argument("--music")
    parser.add_argument("--music-offset", type=float, default=0.0, dest="music_offset")
    parser.add_argument("-o", "--out", default=None)
    parser.add_argument("--edl", default=None)
    parser.add_argument("--dry-run", action="store_true", dest="dry_run",
                        help="choose files and write the timeline, render nothing")
    parser.add_argument("--per-source", type=int, default=2, dest="per_source")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="montage", description="Agentic highlight montage")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="analyze sources and build a montage")
    run.add_argument("sources", nargs="+")
    run.add_argument("--goal", help='plain English, e.g. "45s vertical reel"')
    run.add_argument("--target", type=float, default=45.0, help="montage seconds")
    run.add_argument("--min-dur", type=float, default=2.0, dest="min_dur")
    run.add_argument("--max-dur", type=float, default=8.0, dest="max_dur")
    run.add_argument("--per-source", type=int, default=2, dest="per_source")
    run.add_argument("--music")
    run.add_argument("--music-offset", type=float, default=0.0, dest="music_offset")
    run.add_argument("-o", "--out", default=None,
                     help="output file (default: montage_out/video/<months>_montage.mp4)")
    run.add_argument("--edl", default=None,
                     help="timeline file (default: montage_out/json/<name>.edl.json)")
    run.add_argument("--cache", default=None,
                     help="cache root (default: the project's cache, or $MONTAGE_CACHE)")
    run.add_argument("--asr", action="store_true", help="Whisper speech signals")
    run.add_argument("--laugh", action="store_true", help="laughter/applause model")
    run.add_argument("--no-render", action="store_true")
    run.add_argument("--montages", type=int, default=1,
                     help="also cut the next scoring levels into their own montages")
    run.set_defaults(func=_run)

    analyze = sub.add_parser("analyze", help="dump scored windows as JSON")
    analyze.add_argument("sources", nargs="+")
    analyze.add_argument("--out", default=None,
                         help="dump file (default: montage_out/json/windows.json)")
    analyze.add_argument("--cache", default=None,
                         help="cache root (default: the project's cache, or $MONTAGE_CACHE)")
    analyze.add_argument("--asr", action="store_true")
    analyze.add_argument("--laugh", action="store_true")
    analyze.set_defaults(func=_analyze)

    render = sub.add_parser("render", help="render an existing EDL")
    render.add_argument("edl")
    render.add_argument("-o", "--out", default="montage.mp4")
    render.set_defaults(func=_render)

    gui = sub.add_parser("gui", help="browser UI for picking folders and building a montage")
    gui.add_argument("--host", default="127.0.0.1", help="bind address (default: this machine only)")
    gui.add_argument("--port", type=int, default=8765)
    gui.add_argument("--no-browser", action="store_true", dest="no_browser")
    gui.set_defaults(func=_gui)

    listing = sub.add_parser("library", help="census of a folder tree by month and day")
    listing.add_argument("roots", nargs="+")
    listing.add_argument("--month", help="limit the table to one month, e.g. 2026-11")
    _library_flags(listing)
    listing.set_defaults(func=_library)

    day = sub.add_parser("day", help="build from a single day of footage")
    day.add_argument("roots", nargs="+")
    day.add_argument("--date", required=True, help="YYYY-MM-DD")
    day.add_argument("--max-clips", type=int, default=10, dest="max_clips")
    day.add_argument("--target", type=float, help="seconds (default: 5s per chosen file)")
    day.add_argument("--force", action="store_true",
                     help=f"build even when the day has fewer than "
                          f"{library.DAY_READY} videos")
    day.add_argument("--montages", type=int, default=1,
                     help="also cut the next scoring levels into their own montages")
    _library_flags(day)
    _music_flags(day)
    day.set_defaults(func=_day)

    month = sub.add_parser("month", help="spread picks across a month for a recap")
    month.add_argument("roots", nargs="+")
    month.add_argument("--month", required=True, help="YYYY-MM")
    month.add_argument("--videos", type=int, default=None,
                       help="files to spread over the month (default: every file the months "
                            f"hold; a number narrows the pool, at least {pick.MIN_MONTH_VIDEOS})")
    month.add_argument("--target", type=float, help="seconds (default: 5s per chosen file)")
    month.add_argument("--split-orientation", action="store_true", dest="split_orientation",
                       help="write one montage for vertical clips and one for horizontal")
    month.add_argument("--montages", type=int, default=1,
                       help="also cut the next scoring levels into their own montages")
    _library_flags(month)
    _music_flags(month)
    month.set_defaults(func=_month)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (MontageError, FileNotFoundError, ValueError) as exc:
        log(f"error: {exc}")
        return 2
