"""Grade every saved answer and compute the numbers that go in results.json."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .data import SETS, load_set
from .grade import grade_medqa, grade_trivia
from .local_mlx import load_local_answers
from .metrics import bootstrap, reliability_bins, summary, wilson
from .recal import heldout_report
from .runner import load_answers

GRADED_FIELDS = ["model", "set", "id", "answer", "confidence", "token_prob", "gradable", "correct", "exact"]


def grade_rows(rows: list[dict], questions: dict[str, dict[str, dict]]) -> list[dict]:
    out = []
    for r in rows:
        q = questions[r["set"]][r["id"]]
        if r["answer"] is None or r["confidence"] is None:
            g = {"gradable": False, "correct": None, "exact": None}
        elif r["set"] == "medqa":
            g = grade_medqa(r["answer"], q["key"])
        else:
            g = grade_trivia(r["answer"], q["aliases"])
        out.append({**r, **g})
    return out


def _escape_dashes(text):
    """Long dashes in a model's answer are written as the escape text \\u2014 or \\u2013 in the CSV.
    The raw replies in results/raw keep the exact characters (as JSON escapes)."""
    if text is None:
        return None
    return text.replace("\u2014", "\\u2014").replace("\u2013", "\\u2013")


def _block(conf, correct, in_a, n_boot, seed, with_recal=True) -> dict:
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=int)
    block = {"summary": summary(c, y), "ci95": bootstrap(c, y, n_boot=n_boot, seed=seed),
             "bins_equal_width": reliability_bins(c, y)}
    hi = c >= 0.9 - 1e-9
    # when every high-confidence answer is right the bootstrap interval collapses to [1, 1];
    # the Wilson interval does not, so it is reported for this one number
    block["accuracy_at_90_plus_wilson95"] = list(wilson(int(y[hi].sum()), int(hi.sum()))) if hi.any() else None
    if with_recal:
        block["recalibration"] = heldout_report(c, y, in_a, n_boot=n_boot, seed=seed)
    return block


def build(raw_dir: Path, data_dir: Path, sample: dict, out_dir: Path, n_boot: int = 1000, seed: int = 0) -> dict:
    questions = {s: load_set(s, data_dir) for s in SETS}
    rows = [r for r in load_answers(raw_dir) + load_local_answers(raw_dir) if r["which"] == "main"]
    graded = grade_rows(rows, questions)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "graded.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GRADED_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(graded, key=lambda r: (r["model"], r["set"], r["id"])):
            w.writerow({**r, "answer": _escape_dashes(r["answer"])})

    results = {"seed": sample["seed"], "n_bootstrap": n_boot, "binning": "10 equal-width bins on [0,1]; "
               "equal-count ECE uses 10 groups of near-equal size", "models": {}}
    for model in sorted({r["model"] for r in graded}):
        results["models"][model] = {}
        for s in SETS:
            main_ids = sample["sets"][s]["main"]
            half_a = set(sample["sets"][s]["half_a"])
            mine = {r["id"]: r for r in graded if r["model"] == model and r["set"] == s}
            if not mine:
                continue
            ok = [mine[i] for i in main_ids if i in mine and mine[i]["gradable"]]
            entry = {"n_asked": len(main_ids), "n_answered": len(mine),
                     "n_graded": len(ok), "n_not_graded": len(main_ids) - len(ok)}
            if s == "triviaqa":
                entry["accuracy_exact_match"] = float(np.mean([bool(r["exact"]) for r in ok])) if ok else None
                entry["stated_if_graded_exact"] = summary([r["confidence"] for r in ok],
                                                          [int(bool(r["exact"])) for r in ok])
            conf = [r["confidence"] for r in ok]
            corr = [int(bool(r["correct"])) for r in ok]
            in_a = [r["id"] in half_a for r in ok]
            entry["stated"] = _block(conf, corr, in_a, n_boot, seed)
            tok = [r for r in ok if r.get("token_prob") is not None]
            if tok:
                entry["token_probability"] = {
                    "n": len(tok),
                    "spearman_stated_vs_token": _spearman([r["confidence"] for r in tok], [r["token_prob"] for r in tok]),
                    "same_questions_stated": summary([r["confidence"] for r in tok],
                                                     [int(bool(r["correct"])) for r in tok]),
                    **_block([r["token_prob"] for r in tok], [int(bool(r["correct"])) for r in tok],
                             [r["id"] in half_a for r in tok], n_boot, seed)}
            results["models"][model][s] = entry
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(float)
    # average ranks for ties
    for arr, src in ((ra, np.asarray(a, dtype=float)), (rb, np.asarray(b, dtype=float))):
        for v in np.unique(src):
            m = src == v
            arr[m] = arr[m].mean()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def call_totals(raw_dir: Path) -> dict:
    """Seconds and reported cost per model, from the saved CLI metadata (cost is what the CLI
    reports; on a subscription it is a notional figure, not a bill)."""
    out = {}
    for path in sorted(raw_dir.glob("*/*.json")):
        rec = json.loads(path.read_text())
        if "meta" not in rec:
            continue
        m = out.setdefault(rec["model"], {"batches": 0, "seconds": 0.0, "reported_cost_usd": 0.0, "attempts": 0,
                                          "output_tokens": 0, "thinking_tokens": 0})
        m["batches"] += 1
        m["attempts"] += 1 + len(rec.get("previous_attempts", []))
        m["seconds"] += float(rec["meta"].get("seconds") or 0)
        m["reported_cost_usd"] += float(rec["meta"].get("total_cost_usd") or 0)
        usage = rec["meta"].get("usage") or {}
        m["output_tokens"] += int(usage.get("output_tokens") or 0)
        m["thinking_tokens"] += int((usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
    return out
