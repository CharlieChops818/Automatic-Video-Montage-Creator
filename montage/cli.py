"""Command line: python -m montage <command>."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import agent, edl as edlmod, render as rendermod, score
from .util import MontageError, log


def _run(args) -> int:
    cfg = {"target": args.target, "per_source": args.per_source,
           "min_dur": args.min_dur, "max_dur": args.max_dur}
    music = None
    if args.music:
        music = {"file": str(Path(args.music)), "offset": args.music_offset, "volume": 0.45}
    report = agent.run(args.sources, cfg=cfg, goal=args.goal, out=args.out,
                       timeline=args.edl, music=music, cache=args.cache,
                       use_asr=args.asr, use_laugh=args.laugh,
                       do_render=not args.no_render)
    print(json.dumps(report, indent=1))
    return 0


def _analyze(args) -> int:
    windows, words = agent.analyze(args.sources, args.cache, args.asr, args.laugh)
    windows = score.score_windows(windows)
    Path(args.out).write_text(json.dumps({"windows": windows, "words": words}, indent=1))
    print(f"{len(windows)} windows -> {args.out}")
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
    run.add_argument("-o", "--out", default="montage.mp4")
    run.add_argument("--edl", default="edl.json")
    run.add_argument("--cache", default="cache")
    run.add_argument("--asr", action="store_true", help="Whisper speech signals")
    run.add_argument("--laugh", action="store_true", help="laughter/applause model")
    run.add_argument("--no-render", action="store_true")
    run.set_defaults(func=_run)

    analyze = sub.add_parser("analyze", help="dump scored windows as JSON")
    analyze.add_argument("sources", nargs="+")
    analyze.add_argument("--out", default="windows.json")
    analyze.add_argument("--cache", default="cache")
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

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (MontageError, FileNotFoundError, ValueError) as exc:
        log(f"error: {exc}")
        return 2
