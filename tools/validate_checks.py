"""Offline check of a change to the output checks (support.output_problems): run the NEW and the OLD agent's checks
over saved outputs of past runs and list what the new version adds. A new check is safe only if it adds no holds on
passing outputs (reward 1.0). No model calls.

Run inside an image with the agent's dependencies, e.g. (Git Bash):
  MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/w" -v "<competition repo>/units:/units:ro" -w /w \
    --entrypoint python t1-smol:dev tools/validate_checks.py --new agent_smol --old <older agent dir> --runs runs

--runs is a folder of run folders (each with out-<unit>/reward.json), as written by tools/run_units.sh;
--solved <dir> instead checks reference solutions laid out as <dir>/<unit>/out/.
"""
import argparse
import importlib.util
import json
import pathlib
import sys


def load(agent_dir: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, agent_dir / "support.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--new", required=True, type=pathlib.Path, help="agent dir with the changed support.py")
    ap.add_argument("--old", required=True, type=pathlib.Path, help="agent dir to compare against")
    ap.add_argument("--runs", type=pathlib.Path, help="folder of run folders (out-<unit>/reward.json inside)")
    ap.add_argument("--solved", type=pathlib.Path, help="reference solutions: <dir>/<unit>/out/")
    ap.add_argument("--units", type=pathlib.Path, default=pathlib.Path("/units"))
    ap.add_argument("-v", action="store_true", help="also list outputs with no new findings")
    a = ap.parse_args()
    sys.path.insert(0, str(a.new))
    new, old = load(a.new, "support_new"), load(a.old, "support_old")
    outs = []
    if a.solved:
        outs = [("solved", out.parent.name, out) for out in sorted(a.solved.glob("*/out"))]
    elif a.runs:
        for run in sorted(p for p in a.runs.iterdir() if p.is_dir()):
            outs += [(run.name, out.name[4:], out) for out in sorted(run.glob("out-*"))]
    else:
        ap.error("give --runs or --solved")
    rows = []
    for label, unit, out in outs:
        task = a.units / unit
        if not (task / "instruction.md").is_file():
            continue
        reward = (json.loads((out / "reward.json").read_text()).get("reward") if (out / "reward.json").is_file()
                  else (1.0 if label == "solved" else None))
        if reward is None:
            continue
        instruction = new.scrub((task / "instruction.md").read_text(encoding="utf-8"))
        inputs = frozenset(p.name for p in new.input_files(task))
        before = old.output_problems(out, instruction, inputs, task)
        after = new.output_problems(out, instruction, inputs, task)
        added = [p for p in after if p not in before]
        rows.append((label, unit, reward, added, [p for p in added if new.holds_finish(p)]))
    for passed in (True, False):
        print("=" * 30, "PASSING" if passed else "FAILING", "outputs")
        for label, unit, reward, added, holds in rows:
            if (reward == 1.0) == passed and (added or a.v):
                print(f"{'HOLD' if holds else 'ok  '} {label:18s} {unit:48s} new={len(added)} new_holds={len(holds)}")
                for p in added:
                    print("      +", p[:300])
    for passed, name in ((True, "passing"), (False, "failing")):
        sel = [r for r in rows if (r[2] == 1.0) == passed]
        print(f"{name} outputs: {len(sel)}  with new findings: {sum(bool(r[3]) for r in sel)}"
              f"  with new holds: {sum(bool(r[4]) for r in sel)}")


if __name__ == "__main__":
    main()
