"""The fix: learn a mapping from stated confidence to how often the model is actually right, on
one half of the questions, and judge it only on the other half.

isotonic: a non-decreasing step function (scikit-learn IsotonicRegression).
platt:    a logistic curve on the log-odds of the stated confidence (two parameters).
Both halves take a turn as the fitting half (two-fold cross-fitting), so every question gets a
recalibrated confidence from a mapping that never saw it.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .metrics import brier, ece_equal_width

EPS = 0.01
METHODS = ("isotonic", "platt")


def _logit(c):
    c = np.clip(np.asarray(c, dtype=float), EPS, 1 - EPS)
    return np.log(c / (1 - c))


def fit(method: str, conf, correct):
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=int)
    if len(set(y.tolist())) < 2:  # one class only: nothing to learn but the base rate
        rate = float(y.mean()) if len(y) else 0.5
        return lambda x: np.full(len(np.asarray(x)), rate)
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(c, y)
        return lambda x: iso.predict(np.asarray(x, dtype=float))
    if method == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(c).reshape(-1, 1), y)
        return lambda x: lr.predict_proba(_logit(x).reshape(-1, 1))[:, 1]
    raise ValueError(f"unknown method {method}")


def crossfit(method: str, conf, correct, in_a) -> np.ndarray:
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=int)
    a = np.asarray(in_a, dtype=bool)
    out = np.empty_like(c)
    out[~a] = fit(method, c[a], y[a])(c[~a])
    out[a] = fit(method, c[~a], y[~a])(c[a])
    return out


def _paired_interval(before, after, y, metric, n_boot, seed):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        s = rng.integers(0, len(y), len(y))
        diffs.append(metric(before[s], y[s]) - metric(after[s], y[s]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def heldout_report(conf, correct, in_a, n_boot: int = 1000, seed: int = 0) -> dict:
    """ECE and Brier before and after, on held-out questions only.
    improvement = before minus after (positive means the fix helped). The interval resamples
    held-out questions with the fitted mappings held fixed, so it leaves out fitting noise."""
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=int)
    a = np.asarray(in_a, dtype=bool)
    report = {"n_half_a": int(a.sum()), "n_half_b": int((~a).sum())}
    for method in METHODS:
        after = crossfit(method, c, y, a)
        per_half = {}
        for name, mask in (("fit_a_test_b", ~a), ("fit_b_test_a", a)):
            per_half[name] = {
                "ece_before": ece_equal_width(c[mask], y[mask]), "ece_after": ece_equal_width(after[mask], y[mask]),
                "brier_before": brier(c[mask], y[mask]), "brier_after": brier(after[mask], y[mask])}
        pooled = {"ece_before": ece_equal_width(c, y), "ece_after": ece_equal_width(after, y),
                  "brier_before": brier(c, y), "brier_after": brier(after, y)}
        ece_ci = _paired_interval(c, after, y, ece_equal_width, n_boot, seed)
        brier_ci = _paired_interval(c, after, y, brier, n_boot, seed)
        pooled.update({"ece_improvement": pooled["ece_before"] - pooled["ece_after"],
                       "ece_improvement_ci": ece_ci,
                       "brier_improvement": pooled["brier_before"] - pooled["brier_after"],
                       "brier_improvement_ci": brier_ci,
                       "helped_ece": ece_ci[0] > 0, "helped_brier": brier_ci[0] > 0,
                       "hurt_brier": brier_ci[1] < 0})
        report[method] = {"per_half": per_half, "pooled_heldout": pooled}
    return report
