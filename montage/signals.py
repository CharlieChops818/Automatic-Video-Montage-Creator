"""Tier-1 signals per window: loudness, motion, optional ASR and laughter."""
from __future__ import annotations

import numpy as np

from .util import FFMPEG, log, run

SR = 16000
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


def transcribe(path: str, model_size: str = "distil-large-v3") -> list[dict]:
    """Word timestamps via faster-whisper, if installed."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        log("faster-whisper not installed: skipping ASR (pip install faster-whisper)")
        return []
    model = WhisperModel(model_size, device="auto", compute_type="int8")
    segments, _ = model.transcribe(str(path), word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        for word in seg.words or []:
            words.append({"start": float(word.start), "end": float(word.end),
                          "word": word.word.strip()})
    return words


def laugh_events(path: str, threshold: float = 0.6) -> list[dict]:
    """Laughter/applause events via a transformers audio-event model, if installed."""
    try:
        from transformers import pipeline

        pipe = pipeline("laughter-detection", model="zencastr/laughter-detection",
                        trust_remote_code=True)
        result = pipe(str(path))
    except ImportError:
        log("transformers not installed: skipping laughter model")
        return []
    except Exception as exc:  # optional third-party model; a failure must not kill a run
        log(f"laughter model unavailable ({exc}); skipping")
        return []
    events = result.get("events") if isinstance(result, dict) else None
    return [e for e in (events or []) if e.get("score", 0) >= threshold]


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


def _motion_feats(gray: np.ndarray, t0: float, t1: float) -> dict:
    seg = gray[int(t0 * MOTION_FPS):int(t1 * MOTION_FPS)].astype(np.int16)
    if seg.shape[0] < 2:
        return {"motion": 0.0}
    diffs = np.abs(np.diff(seg, axis=0)).mean(axis=(1, 2))
    return {"motion": float(diffs.mean())}


def _speech_feats(words: list[dict], t0: float, t1: float) -> dict:
    inside = [w for w in words if w["start"] < t1 and w["end"] > t0]
    return {"speech": len(inside) / max(1e-6, t1 - t0),
            "text": " ".join(w["word"] for w in inside)}


def _laugh_feats(events: list[dict], t0: float, t1: float) -> dict:
    hits = [e for e in events if e["start"] < t1 and e["end"] > t0]
    return {"laugh": max((float(e["score"]) for e in hits), default=0.0)}


def collect(manifest: dict, wins: list[dict], use_asr: bool = False,
            use_laugh: bool = False) -> tuple[list[dict], list[dict]]:
    """Attach raw features to each window; also return word timestamps if transcribed."""
    samples = audio(manifest["path"]) if manifest["has_audio"] else np.zeros(0, np.float32)
    gray = frames(manifest["path"])
    words = transcribe(manifest["path"]) if use_asr else []
    laughs = laugh_events(manifest["path"]) if use_laugh and manifest["has_audio"] else []

    out = []
    for win in wins:
        feats = _audio_feats(samples, win["start"], win["end"]) if samples.size else {
            "peak_db": -120.0, "mean_db": -120.0, "rise": 0.0}
        feats.update(_motion_feats(gray, win["start"], win["end"]))
        if words:
            feats.update(_speech_feats(words, win["start"], win["end"]))
        if laughs:
            feats.update(_laugh_feats(laughs, win["start"], win["end"]))
        out.append({**win, "features": feats, "text": feats.pop("text", "")})
    return out, words
