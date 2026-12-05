"""Per-source feature normalisation and weighted scoring."""
from __future__ import annotations

import math

import numpy as np

FEATURES = ("loud", "laugh", "motion", "speech")
WEIGHTS = {"loud": 0.35, "laugh": 0.25, "motion": 0.2, "speech": 0.1}


def composite(feats: dict) -> dict:
    """Raw per-window metrics on comparable-ish scales."""
    return {
        "loud": feats.get("peak_db", -120.0) + 0.5 * feats.get("rise", 0.0),
        "laugh": feats.get("laugh", 0.0),
        "motion": math.log1p(max(feats.get("motion", 0.0), 0.0)),
        "speech": feats.get("speech", 0.0),
    }


def robust_unit(values: np.ndarray) -> np.ndarray:
    """Min-max over the 10th..90th percentile, clipped to 0..1."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    lo, hi = np.percentile(values, [10, 90])
    if hi - lo < 1e-9:
        return np.full_like(values, 0.5)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _score_group(group: list[dict], weight_map: dict) -> None:
    comp = {f: np.array([composite(w["features"])[f] for w in group]) for f in FEATURES}
    norm = {f: robust_unit(v) for f, v in comp.items()}
    live = [f for f in FEATURES if np.ptp(norm[f]) > 1e-9]  # drop dead signals
    total = sum(weight_map.get(f, 0.0) for f in live) or 1.0
    for i, win in enumerate(group):
        win["features_n"] = {f: round(float(norm[f][i]), 4) for f in FEATURES}
        win["score"] = round(
            sum(weight_map.get(f, 0.0) * float(norm[f][i]) for f in live) / total, 4)


def score_windows(wins: list[dict], weight_map: dict | None = None) -> list[dict]:
    """Normalise within each source, then combine into a 0..1 score."""
    weight_map = weight_map or WEIGHTS
    by_src: dict[str, list[dict]] = {}
    for win in wins:
        by_src.setdefault(win["src"], []).append(win)

    for group in by_src.values():
        if len(group) >= 3:
            _score_group(group, weight_map)
    sparse = [w for g in by_src.values() if len(g) < 3 for w in g]
    if sparse:  # too few windows in a source to rank within it: pool them instead
        _score_group(sparse, weight_map)
    return wins
