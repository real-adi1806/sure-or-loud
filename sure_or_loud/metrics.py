"""Calibration metrics. conf is a probability in [0, 1]; correct is 0 or 1.

ECE (expected calibration error) = sum over bins of (bin share of answers) x |bin accuracy minus bin
mean confidence|.
  equal width: 10 bins [0, 0.1), [0.1, 0.2), ... [0.9, 1.0]; a stated 90 or 95 or 100 all fall in
               the last bin.
  equal count: answers sorted by confidence and cut into 10 groups of (nearly) equal size; tied
               confidences may land in neighbouring groups.
"""
from __future__ import annotations

import numpy as np

N_BINS = 10
HIGH = 0.9


def _arrays(conf, correct):
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=float)
    if c.shape != y.shape:
        raise ValueError("conf and correct differ in length")
    return c, y


def bin_index(conf, n_bins: int = N_BINS) -> np.ndarray:
    c = np.asarray(conf, dtype=float)
    return np.clip(np.floor(c * n_bins + 1e-9).astype(int), 0, n_bins - 1)


def reliability_bins(conf, correct, n_bins: int = N_BINS) -> list[dict]:
    c, y = _arrays(conf, correct)
    idx = bin_index(c, n_bins)
    out = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        out.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": n,
                    "mean_conf": float(c[m].mean()) if n else None,
                    "accuracy": float(y[m].mean()) if n else None})
    return out


def ece_equal_width(conf, correct, n_bins: int = N_BINS) -> float:
    c, y = _arrays(conf, correct)
    if len(c) == 0:
        return float("nan")
    idx = bin_index(c, n_bins)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(y[m].mean() - c[m].mean())
    return float(total / len(c))


def ece_equal_count(conf, correct, n_bins: int = N_BINS) -> float:
    c, y = _arrays(conf, correct)
    if len(c) == 0:
        return float("nan")
    order = np.argsort(c, kind="stable")
    total = 0.0
    for grp in np.array_split(order, min(n_bins, len(c))):
        if len(grp):
            total += len(grp) * abs(y[grp].mean() - c[grp].mean())
    return float(total / len(c))


def brier(conf, correct) -> float:
    c, y = _arrays(conf, correct)
    return float(np.mean((c - y) ** 2)) if len(c) else float("nan")


def auroc(conf, correct) -> float:
    """Chance that a randomly picked right answer was given a higher confidence than a randomly
    picked wrong one (ties count half). 0.5 means confidence does not separate them at all."""
    c, y = _arrays(conf, correct)
    pos, neg = c[y == 1], c[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def summary(conf, correct) -> dict:
    c, y = _arrays(conf, correct)
    hi = c >= HIGH - 1e-9
    return {
        "n": int(len(c)),
        "accuracy": float(y.mean()) if len(c) else float("nan"),
        "mean_confidence": float(c.mean()) if len(c) else float("nan"),
        "overconfidence": float(c.mean() - y.mean()) if len(c) else float("nan"),
        "ece_equal_width": ece_equal_width(c, y),
        "ece_equal_count": ece_equal_count(c, y),
        "brier": brier(c, y),
        "auroc": auroc(c, y),
        "share_at_90_plus": float(hi.mean()) if len(c) else float("nan"),
        "n_at_90_plus": int(hi.sum()),
        "accuracy_at_90_plus": float(y[hi].mean()) if hi.any() else float("nan"),
    }


def bootstrap(conf, correct, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile intervals for every number in summary(), resampling questions with replacement."""
    c, y = _arrays(conf, correct)
    rng = np.random.default_rng(seed)
    keys = [k for k in summary(c[:1], y[:1]) if k not in ("n", "n_at_90_plus")]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        s = rng.integers(0, len(c), len(c))
        r = summary(c[s], y[s])
        for k in keys:
            draws[k].append(r[k])
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    out = {}
    for k, v in draws.items():
        arr = np.asarray(v, dtype=float)
        arr = arr[~np.isnan(arr)]
        out[k] = [float(np.percentile(arr, lo)), float(np.percentile(arr, hi))] if len(arr) else [None, None]
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(mid - half), float(mid + half))
