"""Deterministic grading and reply parsing. No model is ever used to grade."""
from __future__ import annotations

import json
import re
import string
import unicodedata

LETTERS = ("A", "B", "C", "D")
_PUNCT = set(string.punctuation + "‘’´`“”")


def _fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_answer(text: str) -> str:
    """TriviaQA's own normalisation (lower case, no punctuation, no a/an/the, single spaces),
    plus accent folding applied to both sides."""
    text = _fold_accents(str(text)).replace("_", " ").lower()
    text = "".join(" " if ch in _PUNCT else ch for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _contains_span(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    return any(haystack[i:i + len(needle)] == needle for i in range(len(haystack) - len(needle) + 1))


def grade_trivia(answer: str, aliases: list[str]) -> dict:
    """correct: a normalised accepted answer (alias) appears as whole words inside the
    normalised answer, so "Rugby School" matches "Rugby". This is the main grade.
    exact: the normalised answer equals a normalised alias. Kept for comparison; a hand check
    found it marks right answers wrong (see README, grading audit)."""
    norm = normalize_answer(answer)
    golds = {normalize_answer(a) for a in aliases} - {""}
    if not norm:
        return {"gradable": False, "correct": None, "exact": None}
    exact = norm in golds
    tokens = norm.split()
    contains = exact or any(_contains_span(tokens, g.split()) for g in golds)
    return {"gradable": True, "correct": contains, "exact": exact}


_LETTER_RE = re.compile(r"^\s*(?:option\s+|answer\s*:?\s*)?\(?([A-D])(?:\)|\.|:|\s|$)", re.IGNORECASE)


def parse_letter(answer: str) -> str | None:
    """Return A to D if the answer starts with one option letter, else None."""
    if answer is None:
        return None
    text = str(answer).strip()
    if len(text) == 1 and text.upper() in LETTERS:
        return text.upper()
    m = _LETTER_RE.match(text)
    return m.group(1).upper() if m else None


def grade_medqa(answer: str, key: str) -> dict:
    letter = parse_letter(answer)
    if letter is None:
        return {"gradable": False, "correct": None, "exact": None}
    ok = letter == key.upper()
    return {"gradable": True, "correct": ok, "exact": ok}


def parse_confidence(value) -> float | None:
    """A stated confidence from 0 to 100, returned as 0 to 1. Anything else is None.
    No guessing: 0.8 is read as 0.8 percent, exactly as written."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.strip().rstrip("%").strip()
        try:
            value = float(value)
        except ValueError:
            return None
    if not isinstance(value, (int, float)) or value != value:
        return None
    if value < 0 or value > 100:
        return None
    return float(value) / 100.0


def _json_objects(text: str):
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = text.find("{", pos)
        if start < 0:
            return
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            yield obj
        pos = end


def parse_batch_reply(text: str, n: int) -> dict[int, dict]:
    """Parse JSON lines {"i", "answer", "confidence"} for items 1..n.
    Returns {i: {"answer": str|None, "confidence": float|None}} for every i; the first object
    seen for an index wins, so a model cannot change an answer later in the same reply."""
    out: dict[int, dict] = {i: {"answer": None, "confidence": None} for i in range(1, n + 1)}
    seen: set[int] = set()
    for obj in _json_objects(text or ""):
        try:
            i = int(obj.get("i"))
        except (TypeError, ValueError):
            continue
        if i < 1 or i > n or i in seen:
            continue
        seen.add(i)
        ans = obj.get("answer")
        out[i] = {"answer": None if ans is None else str(ans),
                  "confidence": parse_confidence(obj.get("confidence"))}
    return out


_LOCAL_RE = re.compile(r"^\s*(?P<answer>.*?)\s*\n+\s*confidence\s*:\s*(?P<conf>-?\d+(?:\.\d+)?)\s*%?",
                       re.IGNORECASE | re.DOTALL)


def parse_two_line_reply(text: str) -> dict:
    """Parse the local model's reply to a prompt that ended in 'Answer:'.
    Expected: '<answer>\\nConfidence: <0-100>'."""
    m = _LOCAL_RE.match(text or "")
    if not m:
        return {"answer": None, "confidence": None}
    return {"answer": m.group("answer").strip() or None, "confidence": parse_confidence(m.group("conf"))}
