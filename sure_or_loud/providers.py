"""Ways to ask a model: the Claude Code CLI (`claude -p`, already logged in) or any
OpenAI-compatible chat endpoint. Every CLI call is booked in a ledger first, and the ledger
refuses calls past a hard cap."""
from __future__ import annotations

import csv
import fcntl
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LEDGER_FIELDS = ["call_no", "utc_time", "provider", "model", "purpose", "set", "batch", "n_questions"]

# Environment variables that would tie a child `claude` process to a parent session or override
# its settings (for example an inherited effort level). Removed so each call starts clean.
_STRIP_ENV = {
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_EFFORT", "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_SESSION_ATTENDED", "CLAUDE_CODE_MESSAGING_SOCKET",
    "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_CODE_BRIDGE_SESSION_ID", "CLAUDE_CODE_CHILD_NOTES_DIR",
    "CLAUDE_PID", "CLAUDE_CODE_STARTER_READS_FOLDER_SETTINGS",
}


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """One CSV row per model call, written before the call. Safe across threads and processes."""

    def __init__(self, path: Path, max_calls: int):
        self.path = Path(path)
        self.max_calls = max_calls

    def count(self) -> int:
        if not self.path.exists():
            return 0
        with open(self.path, newline="") as f:
            rows = [r for r in csv.reader(f) if r]
        return max(0, len(rows) - 1) if rows and rows[0] == LEDGER_FIELDS else len(rows)

    def reserve(self, **fields) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                rows = [r for r in csv.reader(f) if r]
                has_header = bool(rows) and rows[0] == LEDGER_FIELDS
                used = len(rows) - 1 if has_header else len(rows)
                if used >= self.max_calls:
                    raise BudgetExceeded(f"ledger {self.path} already holds {used} calls; cap is {self.max_calls}")
                w = csv.writer(f)
                if not has_header and not rows:
                    w.writerow(LEDGER_FIELDS)
                call_no = used + 1
                row = {"call_no": call_no, "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       **fields}
                w.writerow([row.get(k, "") for k in LEDGER_FIELDS])
                f.flush()
                return call_no
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


class ClaudeCLI:
    name = "claude-cli"

    def __init__(self, model: str, ledger: Ledger, timeout: int = 1200, cwd: Path | None = None):
        self.model = model
        self.ledger = ledger
        self.timeout = timeout
        self.cwd = Path(cwd) if cwd else None

    def command(self, system: str) -> list[str]:
        return ["claude", "-p", "--safe-mode", "--model", self.model, "--system-prompt", system, "--tools", "",
                "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
                "--disable-slash-commands", "--output-format", "json"]

    def ask(self, system: str, user: str, **book) -> dict:
        call_no = self.ledger.reserve(provider=self.name, model=self.model, **book)
        env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
        t0 = time.time()
        try:
            proc = subprocess.run(self.command(system), input=user, capture_output=True, text=True,
                                  timeout=self.timeout, env=env, cwd=self.cwd)
            stdout, rc, err = proc.stdout, proc.returncode, proc.stderr[-2000:]
        except subprocess.TimeoutExpired:
            stdout, rc, err = "", -9, "timeout"
        secs = round(time.time() - t0, 1)
        meta = {"call_no": call_no, "returncode": rc, "seconds": secs, "stderr_tail": err}
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            return {"text": stdout, "ok": False, "meta": meta}
        keep = ("is_error", "subtype", "duration_ms", "duration_api_ms", "num_turns", "total_cost_usd",
                "usage", "modelUsage", "stop_reason")
        meta.update({k: payload.get(k) for k in keep if k in payload})
        ok = rc == 0 and not payload.get("is_error")
        return {"text": payload.get("result") or "", "ok": ok, "meta": meta}


class OpenAICompatible:
    """Any server that speaks POST {base_url}/chat/completions. The key, if any, is read from the
    environment variable you name and is never printed or saved."""
    name = "openai"

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, timeout: int = 600,
                 max_tokens: int = 4096, ledger: Ledger | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.ledger = ledger

    def ask(self, system: str, user: str, **book) -> dict:
        call_no = self.ledger.reserve(provider=self.name, model=self.model, **book) if self.ledger else None
        body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        t0 = time.time()
        meta = {"call_no": call_no}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                payload = json.loads(r.read())
        except Exception as exc:  # network or server error: recorded, never fatal for the batch loop
            meta.update({"error": type(exc).__name__, "seconds": round(time.time() - t0, 1)})
            return {"text": "", "ok": False, "meta": meta}
        meta.update({"seconds": round(time.time() - t0, 1), "usage": payload.get("usage")})
        text = payload["choices"][0]["message"].get("content") or ""
        return {"text": text, "ok": True, "meta": meta}
