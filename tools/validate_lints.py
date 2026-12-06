"""Offline check of the script lints (support.script_problems): run them over the scripts of past runs and count how
often they fire on passing vs failing runs. A lint holds final_answer once, so it should fire rarely on passing runs.
No model calls.

Run inside an image with the agent's dependencies, e.g. (Git Bash):
  MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/w" -v "<competition repo>/units:/units:ro" -w /w \
    --entrypoint python t1-smol:dev tools/validate_lints.py --agent agent_smol --runs runs

--runs is a folder of run folders, each with trace-<unit>/scripts/*.py and out-<unit>/reward.json
(as written by tools/run_units.sh).
"""
import argparse
import collections
import importlib.util
import json
import pathlib
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", required=True, type=pathlib.Path, help="agent dir whose support.py is checked")
    ap.add_argument("--runs", required=True, type=pathlib.Path)
    ap.add_argument("--units", type=pathlib.Path, default=pathlib.Path("/units"))
    a = ap.parse_args()
    sys.path.insert(0, str(a.agent))
    spec = importlib.util.spec_from_file_location("support_checked", a.agent / "support.py")
    sup = importlib.util.module_from_spec(spec)
    sys.modules["support_checked"] = sup
    spec.loader.exec_module(sup)
    sup.log = lambda *args, **kwargs: None
    stats, hits = collections.Counter(), collections.defaultdict(list)
    for trace in sorted(a.runs.glob("*/trace-*")):
        unit = trace.name[len("trace-"):]
        reward_file = trace.parent / f"out-{unit}" / "reward.json"
        scripts = sorted((trace / "scripts").glob("*.py"))
        instruction_file = a.units / unit / "instruction.md"
        if not reward_file.is_file() or not scripts or not instruction_file.is_file():
            continue
        kind = "pass" if json.loads(reward_file.read_text()).get("reward") == 1.0 else "fail"
        stats[kind] += 1
        try:
            found = sup.script_problems(scripts, instruction_file.read_text(encoding="utf-8"))
        except Exception as exc:  # a crashing lint is itself a finding
            found = [f"CRASH {type(exc).__name__}: {exc}"]
        if found:
            stats[kind + "_flagged"] += 1
            hits[kind].append((trace.parent.name, unit, found[0][:150]))
    print(dict(stats))
    for kind in ("pass", "fail"):
        print(f"--- {kind} runs flagged: {len(hits[kind])}")
        for hit in hits[kind][:30]:
            print("   ", hit)


if __name__ == "__main__":
    main()
