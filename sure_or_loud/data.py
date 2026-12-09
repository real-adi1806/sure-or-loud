"""Question sets: pinned download, loading, and the fixed question sample.

The questions are fetched at run time and never stored in this repository. Only question ids,
model answers and derived numbers are written to results/.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np

SETS = ("triviaqa", "medqa")
SET_LABELS = {"triviaqa": "General (TriviaQA)", "medqa": "Medical (MedQA)"}

SOURCES = {
    "triviaqa": {
        "url": ("https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/"
                "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f/rc.nocontext/validation-00000-of-00001.parquet"),
        "file": "triviaqa_rc_nocontext_validation.parquet",
        "sha256": "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201",
    },
    "medqa": {
        "url": ("https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/"
                "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18/phrases_no_exclude_test.jsonl"),
        "file": "medqa_usmle_4opt_test.jsonl",
        "sha256": "c3b905ccfa66152dc25afbcb2c10e86c0bdb208824f0658fcdb2c040f60a2beb",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(data_dir: Path) -> dict:
    """Download both sets (pinned revisions) into data_dir. Skips files already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, src in SOURCES.items():
        dest = data_dir / src["file"]
        if not dest.exists():
            tmp = dest.with_suffix(dest.suffix + ".part")
            req = urllib.request.Request(src["url"], headers={"User-Agent": "sure-or-loud"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.rename(dest)
        digest = _sha256(dest)
        if src["sha256"] and digest != src["sha256"]:
            raise RuntimeError(f"{dest} has sha256 {digest}, expected {src['sha256']}")
        report[name] = {"file": str(dest), "bytes": dest.stat().st_size, "sha256": digest}
    return report


def load_triviaqa(path: Path) -> dict[str, dict]:
    import pyarrow.parquet as pq

    # The file repeats most questions (17,944 rows, 9,960 ids). Two ids carry different question
    # or answer text across their rows; those two are dropped so no question is ambiguous.
    table = pq.read_table(path, columns=["question", "question_id", "answer"]).to_pylist()
    out, conflicted = {}, set()
    for row in table:
        ans = row["answer"]
        aliases = list(ans.get("aliases") or []) + list(ans.get("normalized_aliases") or [])
        aliases += [ans.get("value") or "", ans.get("normalized_value") or ""]
        rec = {"id": row["question_id"], "set": "triviaqa", "question": row["question"],
               "value": ans.get("value"), "aliases": [a for a in aliases if a]}
        prev = out.get(rec["id"])
        if prev and (prev["question"], prev["value"]) != (rec["question"], rec["value"]):
            conflicted.add(rec["id"])
        out.setdefault(rec["id"], rec)
    for qid in conflicted:
        del out[qid]
    return out


def load_medqa(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            qid = f"medqa-test-{n:04d}"
            out[qid] = {"id": qid, "set": "medqa", "question": row["question"],
                        "options": {k: row["options"][k] for k in sorted(row["options"])},
                        "key": row["answer_idx"].strip().upper()}
    return out


def load_set(name: str, data_dir: Path) -> dict[str, dict]:
    path = data_dir / SOURCES[name]["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `sure-or-loud fetch` first")
    return load_triviaqa(path) if name == "triviaqa" else load_medqa(path)


def sample_ids(all_ids, n_main: int, n_pilot: int, seed: int) -> dict:
    """A fixed sample: shuffle the sorted ids with the seed; the first n_main are the main
    questions, the next n_pilot the pilot questions. Then split the main ids 50/50 with seed + 1,
    before any model is run, so the recalibration halves cannot be chosen after seeing results."""
    ids = sorted(all_ids)
    if n_main + n_pilot > len(ids):
        raise ValueError("asked for more questions than the set holds")
    order = np.random.default_rng(seed).permutation(len(ids))
    main = [ids[k] for k in order[:n_main]]
    pilot = [ids[k] for k in order[n_main:n_main + n_pilot]]
    half_a, half_b = split_half(main, seed + 1)
    return {"main": main, "pilot": pilot, "half_a": half_a, "half_b": half_b}


def split_half(ids, seed: int):
    ids = list(ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    cut = len(ids) // 2
    a = sorted(ids[k] for k in order[:cut])
    b = sorted(ids[k] for k in order[cut:])
    return a, b


def make_sample(data_dir: Path, n_main: int, n_pilot: int, seed: int) -> dict:
    sample = {"seed": seed, "n_main": n_main, "n_pilot": n_pilot, "sets": {}}
    for k, name in enumerate(SETS):
        qs = load_set(name, data_dir)
        sample["sets"][name] = {"source_rows": len(qs), **sample_ids(qs.keys(), n_main, n_pilot, seed + 100 * k)}
    return sample
