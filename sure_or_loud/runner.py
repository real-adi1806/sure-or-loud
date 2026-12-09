"""Ask a model a fixed list of questions in batches and save every raw reply.

A batch file that already holds a reply is never asked again, so an interrupted run resumes
without spending calls twice. Question text is never written to results/."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .grade import parse_batch_reply
from .prompts import batch_prompt, system_prompt


def batch_path(out_dir: Path, set_name: str, which: str, k: int) -> Path:
    return out_dir / f"{set_name}_{which}_b{k:02d}.json"


def _done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        rec = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return bool(rec.get("ok"))


def run_batches(provider, model_label: str, set_name: str, which: str, questions: list[dict],
                batch_size: int, out_dir: Path, workers: int = 1, retry_failed: bool = True) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = [questions[i:i + batch_size] for i in range(0, len(questions), batch_size)]
    system = system_prompt(set_name, batched=True)

    def one(k: int) -> Path:
        path = batch_path(out_dir, set_name, which, k)
        if _done(path) or (path.exists() and not retry_failed):
            return path
        qs = batches[k]
        res = provider.ask(system, batch_prompt(qs), purpose=which, set=set_name, batch=k, n_questions=len(qs))
        parsed = parse_batch_reply(res["text"], len(qs))
        n_parsed = sum(1 for v in parsed.values() if v["answer"] is not None and v["confidence"] is not None)
        rec = {"model": model_label, "provider": provider.name, "set": set_name, "which": which, "batch": k,
               "ids": [q["id"] for q in qs], "ok": res["ok"] and n_parsed > 0, "n_parsed": n_parsed,
               "reply_text": res["text"], "meta": res["meta"]}
        if path.exists():
            prev = json.loads(path.read_text())
            rec["previous_attempts"] = prev.get("previous_attempts", []) + [
                {k2: prev.get(k2) for k2 in ("ok", "n_parsed", "meta")}]
        path.write_text(json.dumps(rec, indent=1))  # ASCII escapes keep every byte of the reply
        return path

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(one, range(len(batches))))


def load_answers(raw_dir: Path) -> list[dict]:
    """Every parsed answer under raw_dir/<model>/: one row per question per model."""
    rows = []
    for path in sorted(raw_dir.glob("*/*.json")):
        rec = json.loads(path.read_text())
        if "reply_text" not in rec:
            continue
        parsed = parse_batch_reply(rec["reply_text"], len(rec["ids"]))
        for i, qid in enumerate(rec["ids"], start=1):
            rows.append({"model": rec["model"], "set": rec["set"], "which": rec["which"], "id": qid,
                         "answer": parsed[i]["answer"], "confidence": parsed[i]["confidence"],
                         "token_prob": None, "batch_ok": rec.get("ok", False)})
    return rows
