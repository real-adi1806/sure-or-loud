"""Run a local MLX model one question at a time and record, next to the confidence it states in
words, the probability its own tokens gave the answer.

Token probability:
  medqa:    at the first answer token, the probability mass on the chosen letter divided by the
            mass on all four letters (with and without a leading space).
  triviaqa: the probability of the whole greedy answer, the product of the per-token
            probabilities up to the end of the answer line.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

from .grade import LETTERS, parse_letter, parse_two_line_reply
from .prompts import question_text, system_prompt

MAX_TOKENS = 64
_STOP = re.compile(r"confidence\s*:\s*\d+(?:\.\d+)?\s*%?\s*\n", re.IGNORECASE)


def _letter_ids(tokenizer) -> dict[str, list[int]]:
    ids = {}
    for letter in LETTERS:
        found = set()
        for variant in (letter, " " + letter):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                found.add(toks[0])
        ids[letter] = sorted(found)
    return ids


def build_prompt(tokenizer, q: dict) -> str:
    messages = [{"role": "system", "content": system_prompt(q["set"], batched=False)},
                {"role": "user", "content": question_text(q)}]
    head = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return head + "Answer:"


def answer_one(model, tokenizer, q: dict, letter_ids: dict) -> dict:
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    prompt = mx.array(tokenizer.encode(build_prompt(tokenizer, q), add_special_tokens=False))
    tokens, chosen_lp, letter_mass = [], [], None
    eos = set(getattr(tokenizer, "eos_token_ids", []) or [])
    for step, (tok, logprobs) in enumerate(generate_step(prompt, model, max_tokens=MAX_TOKENS,
                                                         sampler=make_sampler(temp=0.0))):
        tok = int(tok)
        if tok in eos:
            break
        if step == 0:
            letter_mass = {L: float(sum(math.exp(float(logprobs[i])) for i in ids)) for L, ids in letter_ids.items()}
        tokens.append(tok)
        chosen_lp.append(float(logprobs[tok]))
        if _STOP.search(tokenizer.decode(tokens)):
            break
    text = tokenizer.decode(tokens)
    parsed = parse_two_line_reply(text)

    # answer tokens: everything before the first token that carries a newline
    n_ans = len(tokens)
    for k in range(1, len(tokens) + 1):
        if "\n" in tokenizer.decode(tokens[:k]):
            n_ans = k - 1
            break
    token_prob = None
    first_token_is_letter = None
    if q["set"] == "medqa":
        letter = parse_letter(parsed["answer"]) if parsed["answer"] else None
        first_token_is_letter = bool(tokens) and any(tokens[0] in ids for ids in letter_ids.values())
        total = sum(letter_mass.values()) if letter_mass else 0.0
        if letter and first_token_is_letter and total > 0:
            token_prob = letter_mass[letter] / total
    elif n_ans > 0:
        token_prob = math.exp(sum(chosen_lp[:n_ans]))
    return {"id": q["id"], "set": q["set"], "reply_text": text, "answer": parsed["answer"],
            "confidence": parsed["confidence"], "token_prob": token_prob,
            "letter_mass": letter_mass if q["set"] == "medqa" else None,
            "first_token_is_letter": first_token_is_letter, "n_tokens": len(tokens)}


def run_local(model_path: str, model_label: str, questions: list[dict], set_name: str, which: str,
              out_dir: Path) -> Path:
    """Answers go to out_dir/<set>_<which>_local.jsonl, one line per question, resumable."""
    from mlx_lm import load

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{set_name}_{which}_local.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        return path
    model, tokenizer = load(model_path)
    letter_ids = _letter_ids(tokenizer)
    t0 = time.time()
    with open(path, "a") as f:
        for n, q in enumerate(todo, start=1):
            rec = answer_one(model, tokenizer, q, letter_ids)
            rec.update({"model": model_label, "which": which})
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {set_name}: {n}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    return path


def load_local_answers(raw_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(raw_dir.glob("*/*_local.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append({"model": rec["model"], "set": rec["set"], "which": rec["which"], "id": rec["id"],
                         "answer": rec["answer"], "confidence": rec["confidence"],
                         "token_prob": rec["token_prob"], "batch_ok": True})
    return rows
