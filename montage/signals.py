"""Tier-1 signals per window: loudness, motion, optional ASR and laughter."""
from __future__ import annotations

import functools
import os
import tempfile
import threading
from pathlib import Path

import numpy as np

from .segment import parse_scene
from .util import FFMPEG, MontageError, log, run

SR = 16000
ASR_MODEL = "distil-large-v3"
LAUGH_THRESHOLD = 0.6
# Decoder workers, one per clip thread the build runs (``agent.WORKERS``), so concurrent
# transcribe calls are served at once instead of queueing behind a single decoder.
ASR_WORKERS = max(1, min(4, os.cpu_count() or 1))
MOTION_FPS = 6.0
MOTION_W, MOTION_H = 160, 90


def audio(path: str, sr: int = SR) -> np.ndarray:
    """Whole-file mono float32 PCM (16 kHz ~ 115 MB per hour)."""
    raw = run([FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1",
               "-ar", str(sr), "-f", "s16le", "-"])
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def frames(path: str, w: int = MOTION_W, h: int = MOTION_H, fps: float = MOTION_FPS) -> np.ndarray:
    raw = run([FFMPEG, "-v", "error", "-i", str(path), "-an", "-vf",
               f"fps={fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w)


def scan(path: str, threshold: float = 0.25) -> tuple[list[float], np.ndarray]:
    """Scene cuts and motion frames from a *single* decode of the file.

    Both branches run exactly the filters the two-pass version ran -- ``select`` on the
    full-resolution frames for cuts, ``fps`` + ``scale`` + gray for motion -- so windows
    and scores are unchanged; the file is simply decoded once instead of twice.
    """
    # Scene metadata goes to stdout (a Windows path inside a filter argument would need
    # escaping); the small motion frames go to a temp file.
    handle, motion = tempfile.mkstemp(suffix=".gray", prefix="montage-motion-")
    os.close(handle)
    try:
        # nullsink consumes the scene branch inside the graph: a second -map output would
        # fail on clips where select passes no frames at all.
        graph = ("[0:v]split=2[sc][mo];"
                 f"[sc]select='gt(scene,{threshold})',metadata=print:file=-,nullsink;"
                 f"[mo]fps={MOTION_FPS},scale={MOTION_W}:{MOTION_H},format=gray[mov]")
        text = run([FFMPEG, "-v", "error", "-nostats", "-y", "-i", str(path),
                    "-filter_complex", graph,
                    "-map", "[mov]", "-an", "-f", "rawvideo", "-pix_fmt", "gray", motion])
        raw = Path(motion).read_bytes()
    finally:
        try:
            os.unlink(motion)
        except OSError:
            pass
    gray = np.frombuffer(raw, dtype=np.uint8).reshape(-1, MOTION_H, MOTION_W)
    return parse_scene(text.decode(errors="replace")), gray


_ASR_LOCK = threading.Lock()


@functools.lru_cache(maxsize=1)
def _asr_model():
    """The process's Whisper model, built on first use and shared by every worker.

    A folder build with speech on used to build one per worker per clip. ``None`` means
    faster-whisper is not installed, also remembered so the advice is logged once instead
    of once per clip. The decoder workers are what make one shared model usable at all:
    a six-clip folder took 130.2 s with them and 184.5 s without, against 129.0 s for the
    model-per-clip version it replaced.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log("faster-whisper not installed: skipping ASR (pip install faster-whisper)")
        return None
    return WhisperModel(ASR_MODEL, device="auto", compute_type="int8",
                        num_workers=ASR_WORKERS)


def transcribe(path: str) -> list[dict] | None:
    """Word timestamps via faster-whisper; ``None`` when the model is not installed."""
    with _ASR_LOCK:  # shared by every worker, but built by only one of them
        model = _asr_model()
    if model is None:
        return None
    # The shared model is safe to call from several workers at once (ctranslate2 keeps the
    # per-call state itself), and the workers stay parallel like the rest of the pipeline --
    # serialising these calls measured slower than loading a model per worker used to be.
    words = []
    segments, _ = model.transcribe(str(path), word_timestamps=True, vad_filter=True)
    for seg in segments:
        for word in seg.words or []:
            words.append({"start": float(word.start), "end": float(word.end),
                          "word": word.word.strip()})
    return words


def laugh_events(path: str, threshold: float = LAUGH_THRESHOLD) -> list[dict] | None:
    """Laughter/applause events via a transformers model; ``None`` when it is unavailable."""
    try:
        from transformers import pipeline

        pipe = pipeline("laughter-detection", model="zencastr/laughter-detection",
                        trust_remote_code=True)
        result = pipe(str(path))
    except ImportError:
        log("transformers not installed: skipping laughter model")
        return None
    except Exception as exc:  # optional third-party model; a failure must not kill a run
        log(f"laughter model unavailable ({exc}); skipping")
        return None
    events = result.get("events") if isinstance(result, dict) else None
    return [e for e in (events or []) if e.get("score", 0) >= threshold]


def motion_trace(gray: np.ndarray) -> list[float]:
    """Per-frame mean change, so a window's motion outlives the decoded frames.

    Twelve kilobytes per clip instead of the ~10 MB of gray frames, and enough to
    rebuild every window's ``motion`` exactly (see :func:`motion_of`).
    """
    if gray.shape[0] < 2:
        return []
    diffs = np.abs(np.diff(gray.astype(np.int16), axis=0)).mean(axis=(1, 2))
    return [float(value) for value in diffs]


def motion_of(trace: list[float], t0: float, t1: float) -> float:
    """Mean frame change inside a window, from :func:`motion_trace` output."""
    part = trace[int(t0 * MOTION_FPS):int(t1 * MOTION_FPS) - 1]
    return float(np.mean(part)) if len(part) else 0.0


def _audio_feats(samples: np.ndarray, t0: float, t1: float) -> dict:
    seg = samples[int(t0 * SR):int(t1 * SR)]
    hop = SR // 10
    if seg.size < hop:
        return {"peak_db": -120.0, "mean_db": -120.0, "rise": 0.0}
    n = seg.size // hop
    rms = np.sqrt(np.mean(seg[:n * hop].reshape(n, hop) ** 2, axis=1))
    db = 20 * np.log10(rms + 1e-9)
    return {"peak_db": float(db.max()), "mean_db": float(db.mean()),
            "rise": float(db.max() - np.median(db))}


def _speech_feats(words: list[dict], t0: float, t1: float) -> dict:
    inside = [w for w in words if w["start"] < t1 and w["end"] > t0]
    return {"speech": len(inside) / max(1e-6, t1 - t0),
            "text": " ".join(w["word"] for w in inside)}


def _laugh_feats(events: list[dict], t0: float, t1: float) -> dict:
    hits = [e for e in events if e["start"] < t1 and e["end"] > t0]
    return {"laugh": max((float(e["score"]) for e in hits), default=0.0)}


def collect(manifest: dict, wins: list[dict], words: list[dict] | None = None,
            laughs: list[dict] | None = None, gray: np.ndarray | None = None,
            motion: list[float] | None = None
            ) -> tuple[list[dict], list[dict]]:
    """Attach raw features to each window; also hand back the word timestamps used.

    ``words`` and ``laughs`` are timed events the caller already holds: the agent caches them
    per clip, so a rebuild never re-runs Whisper. ``gray`` and ``motion`` work the same way
    for frames -- a cached build hands over a trace instead of decoding again.
    """
    name = Path(manifest["path"]).name
    samples = np.zeros(0, np.float32)
    if manifest["has_audio"]:
        try:
            samples = audio(manifest["path"])
        except MontageError:  # an audio track that cannot be decoded must not kill the build
            log(f"no audio decoded from {name}: scoring it on motion alone")
    if motion is None:
        if gray is None:
            try:
                gray = frames(manifest["path"])
            except MontageError:  # same for a clip whose picture cannot be decoded
                log(f"no frames decoded from {name}: no motion for its windows")
                gray = np.zeros((0, MOTION_H, MOTION_W), np.uint8)
        motion = motion_trace(gray)
    words = words or []
    laughs = laughs or []

    out = []
    for win in wins:
        feats = _audio_feats(samples, win["start"], win["end"]) if samples.size else {
            "peak_db": -120.0, "mean_db": -120.0, "rise": 0.0}
        feats.update({"motion": motion_of(motion, win["start"], win["end"])})
        if words:
            feats.update(_speech_feats(words, win["start"], win["end"]))
        if laughs:
            feats.update(_laugh_feats(laughs, win["start"], win["end"]))
        out.append({**win, "features": feats, "text": feats.pop("text", "")})
    return out, words
