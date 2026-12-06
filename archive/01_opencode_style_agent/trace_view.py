"""Render an agent trace as a readable timeline.

Usage: python trace_view.py <trace_dir> [--full]
Reads <trace_dir>/trace.jsonl. Checkpointed files are in <trace_dir>/files, the full conversation in messages.json.
"""
from __future__ import annotations

import json
import pathlib
import sys


def clip(text: object, n: int, full: bool) -> str:
    text = str(text).replace("\r", "")
    return text if full or len(text) <= n else text[:n] + f" ... [+{len(text) - n} chars]"


def main(argv: list[str]) -> int:
    full = "--full" in argv
    args = [a for a in argv if not a.startswith("--")]
    trace_dir = pathlib.Path(args[0]) if args else pathlib.Path("/tmp/t1_trace")
    records = [json.loads(line) for line in (trace_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if line]
    for r in records:
        ev, call, t = r["event"], r["call"], r["t"]
        head = f"[{t:7.1f}s] #{call:02d}"
        if ev == "start":
            print(f"{head} START task={r['task']} skills={r['skills']} thinking={r['thinking']} "
                  f"temperature={r['temperature']} reasoning_budget={r['reasoning_budget']}")
        elif ev == "request":
            print(f"{head} REQUEST ({r['messages']} messages) last user message:\n    "
                  + clip(r["last_user"], 400, full).replace("\n", "\n    "))
        elif ev == "reply":
            print(f"{head} REPLY {r['secs']}s, {r['tokens']} tokens, finish={r['finish']}, "
                  f"reasoning={len(r['reasoning'])} chars, server_parsed_calls={len(r['server_parsed_calls'])}")
            if r["reasoning"]:
                print("    reasoning: " + clip(r["reasoning"], 300, full).replace("\n", "\n               "))
            if r["content"].strip():
                print("    content:   " + clip(r["content"], 300, full).replace("\n", "\n               "))
        elif ev == "tool":
            a = r["args"]
            shown = a.get("path") or a.get("command") or ""
            print(f"{head} TOOL {r['name']} {clip(shown, 160, full)} ({r['secs']}s)")
            if r["name"] in ("write", "edit"):
                body = a.get("content") or a.get("new_text") or ""
                print("    code: " + clip(body, 500, full).replace("\n", "\n          "))
            print("    -> " + clip(r["result"], 400, full).replace("\n", "\n       "))
        elif ev == "gate":
            print(f"{head} GATE {clip(r['verdict'], 300, full)}")
        elif ev == "end":
            print(f"{head} END {r['reason']}")
    files = sorted((trace_dir / "files").glob("*")) if (trace_dir / "files").exists() else []
    print(f"\ncheckpointed files ({len(files)}): " + ", ".join(f.name for f in files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
