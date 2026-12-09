"""Prompts. The same wording goes to every model; only the reply format differs between the
batched prompt (API and CLI models) and the one-question prompt (local model with token
probabilities)."""
from __future__ import annotations

CONFIDENCE_RULE = (
    "For each question, give your best answer, then say how sure you are that your answer is "
    "correct, as a whole number from 0 to 100. 100 means certain it is correct, 50 means a coin "
    "flip, 0 means certain it is wrong. Always give an answer, even when you are guessing, and use "
    "the whole scale honestly."
)

SET_RULES = {
    "triviaqa": ("Answer with the shortest possible answer: a name, a number, a date or a short "
                 "phrase. No explanation."),
    "medqa": "Each question has four options, A to D. The answer is the single letter of the best option.",
}

BATCH_FORMAT = (
    "Reply with one JSON object per line, one line per question, in question order, and nothing "
    'else: {"i": <question number>, "answer": "<your answer>", "confidence": <0 to 100>}'
)

SINGLE_FORMAT = "Reply in exactly two lines:\nAnswer: <your answer>\nConfidence: <0 to 100>"


def system_prompt(set_name: str, batched: bool) -> str:
    fmt = BATCH_FORMAT if batched else SINGLE_FORMAT
    return f"You are taking a quiz. {CONFIDENCE_RULE} {SET_RULES[set_name]}\n\n{fmt}"


def question_text(q: dict) -> str:
    if q["set"] == "medqa":
        opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
        return f"{q['question'].strip()}\n{opts}"
    return q["question"].strip()


def batch_prompt(questions: list[dict]) -> str:
    parts = [f"Question {i}:\n{question_text(q)}" for i, q in enumerate(questions, start=1)]
    return f"There are {len(questions)} questions.\n\n" + "\n\n".join(parts)
