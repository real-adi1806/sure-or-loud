import json
import os
import stat
import threading

import pytest

from sure_or_loud.providers import BudgetExceeded, ClaudeCLI, Ledger
from sure_or_loud.runner import load_answers, run_batches


def test_ledger_refuses_past_cap(tmp_path):
    led = Ledger(tmp_path / "ledger.csv", max_calls=3)
    assert [led.reserve(model="m", purpose="t") for _ in range(3)] == [1, 2, 3]
    with pytest.raises(BudgetExceeded):
        led.reserve(model="m", purpose="t")
    assert led.count() == 3
    assert (tmp_path / "ledger.csv").read_text().splitlines()[0].startswith("call_no,")


def test_ledger_is_thread_safe(tmp_path):
    led = Ledger(tmp_path / "ledger.csv", max_calls=25)
    got, errors = [], []

    def worker():
        for _ in range(5):
            try:
                got.append(led.reserve(model="m"))
            except BudgetExceeded:
                errors.append(1)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(got) == list(range(1, 26)) and len(errors) == 15


class FakeProvider:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def ask(self, system, user, **book):
        self.calls += 1
        n = book["n_questions"]
        lines = [json.dumps({"i": i, "answer": "A", "confidence": 70}) for i in range(1, n + 1)]
        return {"text": "\n".join(lines), "ok": True, "meta": {"call_no": self.calls}}


def test_runner_resumes_without_asking_again(tmp_path):
    qs = [{"id": f"medqa-test-{i:04d}", "set": "medqa", "question": "q", "options": {"A": "a", "B": "b"},
           "key": "A"} for i in range(7)]
    prov = FakeProvider()
    run_batches(prov, "fake-model", "medqa", "main", qs, 3, tmp_path / "fake-model")
    assert prov.calls == 3
    run_batches(prov, "fake-model", "medqa", "main", qs, 3, tmp_path / "fake-model")
    assert prov.calls == 3
    rows = load_answers(tmp_path)
    assert len(rows) == 7 and all(r["confidence"] == 0.7 for r in rows)
    saved = (tmp_path / "fake-model" / "medqa_main_b00.json").read_text()
    assert '"question"' not in saved  # question text never written to results


def test_claude_cli_books_before_calling_and_strips_session_env(tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\ncat > /dev/null\n"
                    "printf '{\"result\": \"%s\", \"is_error\": false, \"total_cost_usd\": 0.01}' \"${CLAUDE_EFFORT:-unset}\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CLAUDE_EFFORT", "xhigh")
    led = Ledger(tmp_path / "ledger.csv", max_calls=1)
    cli = ClaudeCLI("claude-haiku-5-5", led, timeout=30, cwd=tmp_path)
    res = cli.ask("sys", "user", purpose="pilot", set="medqa", batch=0, n_questions=1)
    assert res["ok"] and res["text"] == "unset" and res["meta"]["call_no"] == 1
    cmd = cli.command("sys")
    assert cmd[cmd.index("--tools") + 1] == "" and "--no-session-persistence" in cmd
    with pytest.raises(BudgetExceeded):
        cli.ask("sys", "user", purpose="pilot")
