"""sure-or-loud: is your AI confident or just loud?"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import tempfile
from pathlib import Path

from .data import SETS, fetch, load_set, make_sample

LOCAL_DEFAULT = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
TITLES = {"claude-haiku-5-5": "Claude Haiku 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5",
          "claude-opus-5-5": "Claude Opus 5.5", "qwen3-4b-2507-4bit-local": "Qwen3 4B (local)"}


def _load_sample(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"{path} is missing: run `sure-or-loud sample` first")
    return json.loads(path.read_text())


def _questions(args, set_name: str) -> list[dict]:
    sample = _load_sample(Path(args.sample))
    qs = load_set(set_name, Path(args.data_dir))
    ids = sample["sets"][set_name][args.which]
    if args.limit:
        ids = ids[:args.limit]
    return [qs[i] for i in ids]


def _sets(arg: str) -> list[str]:
    return list(SETS) if arg == "both" else [arg]


def _leaky_ancestors(path: Path) -> list[str]:
    home, bad = Path.home().resolve(), []
    for p in [path.resolve(), *path.resolve().parents]:
        for name in ("CLAUDE.md", "CLAUDE.local.md", ".git") + ((".claude",) if p != home else ()):
            if (p / name).exists():
                bad.append(str(p / name))
    return bad


def cmd_fetch(args):
    print(json.dumps(fetch(Path(args.data_dir)), indent=1))


def cmd_sample(args):
    sample = make_sample(Path(args.data_dir), args.n, args.pilot, args.seed)
    Path(args.sample).parent.mkdir(parents=True, exist_ok=True)
    Path(args.sample).write_text(json.dumps(sample, indent=1))
    for s, v in sample["sets"].items():
        print(f"{s}: {v['source_rows']} rows, main {len(v['main'])} (halves {len(v['half_a'])}/{len(v['half_b'])}), "
              f"pilot {len(v['pilot'])}")


def cmd_ask(args):
    from .providers import ClaudeCLI, Ledger, OpenAICompatible
    from .runner import run_batches

    ledger = Ledger(Path(args.ledger), args.max_calls) if args.ledger else None
    if args.provider == "claude-cli":
        if ledger is None:
            sys.exit("claude-cli needs --ledger (every call is booked before it is made)")
        cwd = Path(args.cwd) if args.cwd else Path(tempfile.mkdtemp(prefix="sure-or-loud-"))
        bad = _leaky_ancestors(cwd)
        if bad:
            sys.exit("the working folder sits under files a session could pick up: " + ", ".join(bad))
        provider = ClaudeCLI(args.model, ledger, timeout=args.timeout, cwd=cwd)
    else:
        if not args.base_url:
            sys.exit("--base-url is required for --provider openai")
        provider = OpenAICompatible(args.base_url, args.model, args.api_key_env, timeout=args.timeout,
                                    ledger=ledger)
    label = args.label or args.model
    for s in _sets(args.set):
        qs = _questions(args, s)
        paths = run_batches(provider, label, s, args.which, qs, args.batch_size,
                            Path(args.raw_dir) / label, workers=args.workers)
        for p in paths:
            rec = json.loads(p.read_text())
            print(f"{label} {s} batch {rec['batch']}: ok={rec['ok']} parsed {rec['n_parsed']}/{len(rec['ids'])} "
                  f"in {rec['meta'].get('seconds')}s (call {rec['meta'].get('call_no')})")
    if ledger:
        print(f"ledger: {ledger.count()} of {ledger.max_calls} calls used")


def cmd_local(args):
    from .local_mlx import run_local

    for s in _sets(args.set):
        qs = _questions(args, s)
        path = run_local(args.model_path, args.label, qs, s, args.which, Path(args.raw_dir) / args.label)
        print(f"{args.label} {s}: answers in {path}")


def cmd_report(args):
    from .report import build, call_totals

    sample = _load_sample(Path(args.sample))
    res = build(Path(args.raw_dir), Path(args.data_dir), sample, Path(args.out), n_boot=args.boot, seed=args.seed)
    res["calls"] = call_totals(Path(args.raw_dir))
    Path(args.out, "results.json").write_text(json.dumps(res, indent=1))
    for model, sets in res["models"].items():
        for s, e in sets.items():
            m = e["stated"]["summary"]
            print(f"{model:32s} {s:9s} graded {e['n_graded']}/{e['n_asked']} acc {m['accuracy']:.3f} "
                  f"conf {m['mean_confidence']:.3f} ECE {m['ece_equal_width']:.3f} Brier {m['brier']:.3f} "
                  f">=90: {m['share_at_90_plus']:.2f} right {m['accuracy_at_90_plus']:.3f}")


def cmd_plot(args):
    from .plot import reliability_figure, token_figure

    res = json.loads(Path(args.results).read_text())
    order = args.models or list(res["models"])
    titles = {**TITLES, **dict(t.split("=", 1) for t in (args.titles or []))}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reliability_figure(res, order, titles, out / "reliability.png")
    print(out / "reliability.png")
    for model in order:
        if any("token_probability" in e for e in res["models"][model].values()):
            token_figure(res, model, out / "local_stated_vs_token.png",
                         f"{titles.get(model, model)}: words vs its own tokens")
            print(out / "local_stated_vs_token.png")


def cmd_audit(args):
    """Write a sheet of graded general-knowledge answers for a person to check by hand.
    The sheet holds question text, so it goes to the data folder, never to results/."""
    from .report import grade_rows
    from .runner import load_answers
    from .local_mlx import load_local_answers

    qs = {s: load_set(s, Path(args.data_dir)) for s in SETS}
    rows = [r for r in load_answers(Path(args.raw_dir)) + load_local_answers(Path(args.raw_dir))
            if r["which"] == "main" and r["set"] == "triviaqa" and (not args.models or r["model"] in args.models)]
    graded = [r for r in grade_rows(rows, qs) if r["gradable"]]
    if args.disagreements:  # every answer where the contains and exact graders differ
        pick = [r for r in graded if r["correct"] != r["exact"]]
        out = Path(args.data_dir) / "audit_disagreements.csv"
    else:
        pick = random.Random(args.seed).sample(graded, min(args.n, len(graded)))
        out = Path(args.data_dir) / "audit_sheet.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "id", "question", "gold_aliases", "answer", "grader_contains", "grader_exact", "human_says_correct"])
        for r in pick:
            q = qs["triviaqa"][r["id"]]
            w.writerow([r["model"], r["id"], q["question"], " | ".join(sorted(set(q["aliases"]))[:12]), r["answer"],
                        r["correct"], r["exact"], ""])
    print(out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="sure-or-loud", description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--sample", default="splits/questions.json")
    p.add_argument("--raw-dir", default="results/raw")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("fetch", help="download both question sets (pinned revisions)").set_defaults(fn=cmd_fetch)

    sp = sub.add_parser("sample", help="fix the question sample and the 50/50 split")
    sp.add_argument("--n", type=int, default=300)
    sp.add_argument("--pilot", type=int, default=10)
    sp.add_argument("--seed", type=int, default=16)
    sp.set_defaults(fn=cmd_sample)

    for name, helptext in (("ask", "ask a model through the claude CLI or an OpenAI-compatible endpoint"),
                           ("local", "ask a local MLX model and record token probabilities")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--set", choices=[*SETS, "both"], default="both")
        sp.add_argument("--which", choices=["main", "pilot"], default="main")
        sp.add_argument("--limit", type=int, default=0, help="only the first N questions of the sample")
        sp.add_argument("--label", default=None)
        if name == "ask":
            sp.add_argument("--provider", choices=["claude-cli", "openai"], required=True)
            sp.add_argument("--model", required=True)
            sp.add_argument("--batch-size", type=int, default=50)
            sp.add_argument("--workers", type=int, default=2)
            sp.add_argument("--timeout", type=int, default=1200)
            sp.add_argument("--ledger", default=None, help="CSV call ledger (required for claude-cli)")
            sp.add_argument("--max-calls", type=int, default=60)
            sp.add_argument("--base-url", default=None, help="for --provider openai, e.g. http://127.0.0.1:8080/v1")
            sp.add_argument("--api-key-env", default=None, help="name of the env var holding the key, if any")
            sp.add_argument("--cwd", default=None, help="folder the claude CLI runs in (default: a new temp folder)")
            sp.set_defaults(fn=cmd_ask)
        else:
            sp.add_argument("--model-path", default=LOCAL_DEFAULT)
            sp.set_defaults(fn=cmd_local, label="qwen3-4b-2507-4bit-local")

    sp = sub.add_parser("report", help="grade everything and write results/results.json")
    sp.add_argument("--out", default="results")
    sp.add_argument("--boot", type=int, default=1000)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("plot", help="draw the reliability diagrams")
    sp.add_argument("--results", default="results/results.json")
    sp.add_argument("--out", default="figures")
    sp.add_argument("--models", nargs="*")
    sp.add_argument("--titles", nargs="*", help="model=Title pairs")
    sp.set_defaults(fn=cmd_plot)

    sp = sub.add_parser("audit", help="write a hand-check sheet of graded general answers")
    sp.add_argument("--n", type=int, default=30)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--models", nargs="*")
    sp.add_argument("--disagreements", action="store_true", help="list every contains/exact disagreement instead")
    sp.set_defaults(fn=cmd_audit)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
