"""EDL -> mp4 with ffmpeg: normalise each clip, concat, mix music with ducking."""
from __future__ import annotations

import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .util import FFMPEG, MontageError, guard_output, log, run

# One segment per core: on a 12-core machine a 21-clip montage went from 114s to 54s
# and 12 was within 4% of every clip at once, so the core count is the sane default.
WORKERS = max(1, os.cpu_count() or 1)


def _filter(w: int, h: int, fps: int, fit: str) -> str:
    if fit == "fill":
        base = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    else:
        base = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")
    return f"{base},setsar=1,fps={fps}"


def _segment(clip: dict, out: Path, w: int, h: int, fps: int, fit: str,
             crf: int, preset: str) -> None:
    dur = float(clip["dur"])
    cmd = [FFMPEG, "-v", "error", "-y", "-ss", f"{max(0.0, clip['in']):.3f}",
           "-t", f"{dur:.3f}", "-i", clip["src"]]
    if clip.get("source_audio", True) and clip.get("has_audio", True):
        # Stereo 48k for every part: the concat demuxer copies packets, so one mono clip
        # would make the rest of the montage decode as noise and cut the audio short.
        # The short fades kill the click a cut through a waveform leaves behind.
        # Short fades kill the click a cut through a waveform leaves behind; the pad keeps
        # a clip whose audio ends early from pulling the rest of the montage out of sync.
        fade = min(0.015, dur / 4)
        cmd += ["-map", "0:v:0", "-map", "0:a:0",
                "-af", f"aresample=48000,aformat=channel_layouts=stereo,"
                       f"atrim=0:{dur:.3f},asetpts=N/SR/TB,apad=whole_dur={dur:.3f},"
                       f"afade=t=in:st=0:d={fade:.3f},"
                       f"afade=t=out:st={dur - fade:.3f}:d={fade:.3f}"]
    else:  # silent placeholder keeps every part stream-compatible for concat
        cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                "-map", "0:v:0", "-map", "1:a:0"]
    # PCM, not AAC: concatenating copied AAC frames breaks their bit reservoir and the
    # first frames of every part decode as a burst of noise -- the clicks in the montage.
    cmd += ["-vf", _filter(w, h, fps, fit), "-t", f"{dur:.3f}",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "48000", str(out)]
    run(cmd)


def _finish(joined: Path, edl: dict, out: Path, opts: dict) -> None:
    lufs = opts.get("loudness_lufs", -14)
    music = edl.get("music")
    if not music:
        run([FFMPEG, "-v", "error", "-y", "-i", str(joined),
             "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
             "-movflags", "+faststart", str(out)])
        return
    offset = float(music.get("offset", 0.0))
    volume = float(music.get("volume", 0.45))
    # force stereo before the mix, otherwise amix collapses to the mono source layout
    chain = ("[0:a]aformat=channel_layouts=stereo,asplit=2[speech][key];"
             f"[1:a]aformat=channel_layouts=stereo,volume={volume}[bed];"
             "[bed][key]sidechaincompress=threshold=0.03:ratio=8:attack=5:release=250[ducked];"
             "[speech][ducked]amix=inputs=2:duration=first:dropout_transition=0,"
             f"loudnorm=I={lufs}:TP=-1.5:LRA=11[mix]")
    run([FFMPEG, "-v", "error", "-y", "-i", str(joined),
         "-ss", f"{offset:.3f}", "-i", music["file"], "-filter_complex", chain,
         "-map", "0:v", "-map", "[mix]", "-c:v", "copy", "-c:a", "aac",
         "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
         "-shortest", str(out)])


def render(edl: dict, out: str | Path, crf: int = 20,
           preset: str = "veryfast", workers: int | None = None) -> Path:
    if not edl.get("clips"):
        raise MontageError("nothing to render")
    opts = edl.get("render", {})
    w, h = int(opts.get("width", 1920)), int(opts.get("height", 1080))
    fps, fit = int(opts.get("fps", 30)), opts.get("fit", "pad")
    # Every ffmpeg below writes with -y, and the clips and the music bed are inputs only: a
    # destination that names one of them is refused before anything is opened.
    music = (edl.get("music") or {}).get("file")
    out = guard_output(Path(out), [c.get("src") for c in edl["clips"]] + [music])
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(out.parent)) as tmp:
        parts = [Path(tmp) / f"{i:03d}.mkv" for i in range(len(edl["clips"]))]
        total, done = len(parts), 0
        done_lock = threading.Lock()

        def one(index: int) -> None:
            nonlocal done
            _segment(edl["clips"][index], parts[index], w, h, fps, fit, crf, preset)
            with done_lock:
                done += 1
                step = done
                # logged inside the lock: the GUI reads these counts for its progress and
                # estimate, and a thread that logged after losing the lock reported 4, then 3
                log(f"clip {step}/{total} rendered")

        # Each segment is its own ffmpeg process, so they can share the cores; the
        # concat below still reads the parts in clip order, so the cut is the same.
        count = max(1, min(int(workers or WORKERS), total))
        if count == 1:
            for index in range(total):
                one(index)
        else:
            log(f"rendering {count} clip(s) at a time")
            with ThreadPoolExecutor(max_workers=count) as pool:
                list(pool.map(one, range(total)))
        listing = Path(tmp) / "concat.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        joined = Path(tmp) / "joined.mkv"
        run([FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", str(joined)])
        _finish(joined, edl, out, opts)

    log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out
