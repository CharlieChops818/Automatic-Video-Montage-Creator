"""EDL -> mp4 with ffmpeg: normalise each clip, concat, mix music with ducking."""
from __future__ import annotations

import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .util import (FFMPEG, MontageError, cache_root, guard_output, key as hashkey,
                   log, run)

# One segment per core: on a 12-core machine a 21-clip montage went from 114s to 54s
# and 12 was within 4% of every clip at once, so the core count is the sane default.
WORKERS = max(1, os.cpu_count() or 1)

# A normalised clip is the expensive half of a render -- one x264 pass each -- so the parts are
# kept under the cache root and handed to every later cut that wants the same seconds of the
# same file: a trim, or a rebuild that drops clips, then pays only for the concatenate and the
# audio. Retention is a lease, not a size cap: a part no build has touched for CLIP_TTL_HOURS
# goes at the start of the next render, and reusing one renews it, so the folder holds the clips
# of the montages still being worked on rather than every montage ever made.
CLIP_CACHE_VERSION = 1  # bumped whenever a cached part stops matching what _segment writes
try:  # a typo in the variable falls back to a week rather than breaking every import
    CLIP_TTL_HOURS = float(os.environ.get("MONTAGE_CLIP_CACHE_TTL") or 168)
except ValueError:
    CLIP_TTL_HOURS = 168.0


def clip_cache(cache=None) -> Path:
    """The reusable parts: ``clips`` under the cache root, made if it is not there yet.

    A root that cannot hold it stops the render with the reason, instead of quietly encoding
    every clip afresh on every edit.
    """
    folder = cache_root(cache) / "clips"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MontageError(f"cannot make the clip cache {folder}: {exc}") from exc
    return folder


def prune_clips(folder: Path) -> int:
    """Delete the parts no build has used for CLIP_TTL_HOURS; returns how many went.

    Also clears the ``.part.mkv`` of a build that was killed mid-encode. A lease of 0 or less
    keeps nothing between builds, and no cutoff ever touches a part that is used now, since
    using one resets its clock (see :func:`_part`).
    """
    cutoff = time.time() - CLIP_TTL_HOURS * 3600
    gone = freed = 0
    for path in folder.glob("*.mkv"):
        try:
            info = path.stat()
            # a lease of zero keeps nothing, and the clock cannot say so: Windows resolves
            # time.time() to 15 ms, so a part written inside that tick ties the cutoff
            if CLIP_TTL_HOURS > 0 and info.st_mtime >= cutoff:
                continue
            path.unlink()
        except OSError:  # another build's part, or one already gone
            continue
        gone += 1
        freed += info.st_size
    if gone:
        lease = (f"{CLIP_TTL_HOURS / 24:g} day(s)" if CLIP_TTL_HOURS >= 24
                 else f"{CLIP_TTL_HOURS:g} hour(s)")
        log(f"clip cache: dropped {gone} part(s) unused for {lease} ({freed / 1e6:.0f} MB)")
    return gone


def _clip_key(clip: dict, w: int, h: int, fps: int, fit: str,
              crf: int, preset: str) -> str:
    """What makes a part reusable: the same seconds of the same file, encoded alike.

    The source's size and mtime are part of the key, so a re-recorded or re-exported file
    gets new parts instead of playing the old footage. The audio flag is the branch
    :func:`_segment` takes, not the two inputs to it: a clip whose audio is off and a silent
    clip cut the same way make the same part, so they share it. A missing file still keys,
    and ffmpeg reports it better than the key could.
    """
    path = Path(clip["src"]).resolve()
    try:
        info = path.stat()
        stamp = (info.st_size, info.st_mtime_ns)
    except OSError:
        stamp = None
    audio = clip.get("source_audio", True) and clip.get("has_audio", True)
    return hashkey(CLIP_CACHE_VERSION, str(path), stamp, round(float(clip["in"]), 3),
                   round(float(clip["dur"]), 3), w, h, fps, fit, crf, preset, bool(audio))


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


def _part(clip: dict, folder: Path, w: int, h: int, fps: int,
          fit: str, crf: int, preset: str) -> tuple[Path, bool]:
    """This clip's normalised part: from the clip cache when it is there, else encoded into it.

    Returns the part and whether it had to be encoded. A fresh part is written under a
    scratch name and renamed into place, so a stopped build leaves no half-file that a later
    one would happily concatenate; the scratch name carries the thread id, so two copies of
    the same clip in one montage never write over each other.
    """
    out = folder / f"{_clip_key(clip, w, h, fps, fit, crf, preset)}.mkv"
    if out.is_file():
        try:
            os.utime(out)  # a part used now starts its lease again
        except OSError:
            pass
        return out, False
    pending = folder / f"{out.stem}.{os.getpid()}-{threading.get_ident()}.part.mkv"
    try:
        _segment(clip, pending, w, h, fps, fit, crf, preset)
        os.replace(pending, out)  # same folder: the part appears whole or not at all
    except BaseException:
        try:
            pending.unlink()
        except OSError:
            pass
        raise
    return out, True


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


def render(edl: dict, out: str | Path, crf: int = 20, preset: str = "veryfast",
           workers: int | None = None, cache: str | Path | None = None) -> Path:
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
        folder = clip_cache(cache)
        prune_clips(folder)  # before any part this build wants is touched
        total, done, encoded = len(edl["clips"]), 0, 0
        parts: list[Path | None] = [None] * total  # every one is set before the concat
        done_lock = threading.Lock()

        def one(index: int) -> None:
            nonlocal done, encoded
            part, fresh = _part(edl["clips"][index], folder, w, h, fps, fit, crf, preset)
            parts[index] = part
            with done_lock:
                done += 1
                encoded += int(fresh)
                step = done
                # logged inside the lock: the GUI reads these counts for its progress and
                # estimate, and a thread that logged after losing the lock reported 4, then 3
                log(f"clip {step}/{total} {'rendered' if fresh else 'cached'}")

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
        if encoded < total:
            log(f"{total - encoded} of {total} clip(s) reused from the clip cache")
        listing = Path(tmp) / "concat.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        joined = Path(tmp) / "joined.mkv"
        run([FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", str(joined)])
        _finish(joined, edl, out, opts)

    log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out
