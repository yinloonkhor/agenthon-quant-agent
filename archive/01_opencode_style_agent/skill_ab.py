"""A/B evaluation of agent skills on the real checker.

For every (unit, arm, repeat) it runs the agent image in a clean container, then runs the unit's own checks in the
sandbox image, and records the reward. An arm is "all" (normal skill loading), "none", or skills joined with "+"
(for example "spec-compliance+derivatives-pricing"). The summary compares each arm with the first arm.

It spends model requests: --dry-run prints the plan and exits. The API key is never read here; it stays in the
env file that is passed to `docker run --env-file`.

  python agent/skill_ab.py --units valid --arms none,all --repeats 3 --env-file .env --out ab-runs/valid1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time

AGENT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "units").is_dir())
SPLITS = json.loads((AGENT_DIR / "splits.json").read_text(encoding="utf-8"))


def pick_units(spec: str) -> list[str]:
    """A split name (train, valid, test), or unit names separated by commas."""
    if spec in ("train", "valid"):
        return list(SPLITS[spec])
    if spec == "test":
        raise SystemExit("refusing to run the test split: it is only for a final candidate, run once, by hand")
    units = [u for u in spec.split(",") if u]
    held_out = set(SPLITS["test"]) & set(units)
    if held_out:
        raise SystemExit(f"refusing to run held-out units: {sorted(held_out)}")
    return units


def docker(args: list[str], timeout: int) -> tuple[int, str]:
    try:
        proc = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, errors="replace")
        return proc.returncode, proc.stdout + proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def bind(src: pathlib.Path, dst: str, readonly: bool = False) -> list[str]:
    return ["--mount", f"type=bind,source={src},target={dst}" + (",readonly" if readonly else "")]


def run_agent(unit: str, arm: str, out: pathlib.Path, trace: pathlib.Path, env_file: str, image: str, timeout: int) -> tuple[int, str]:
    unit_dir = ROOT / "units" / unit
    args = ["run", "--rm", "--env-file", env_file, "-e", f"AGENT_SKILLS={arm}", "-e", "AGENT_TRACE_DIR=/trace",
            *bind(trace, "/trace"), *bind(unit_dir, "/input", True), *bind(out, "/app/output"), *bind(out, "/output"),
            image, "solve", "--task-dir", "/input", "--out", "/app/output"]
    return docker(args, timeout)


def run_checker(unit: str, out: pathlib.Path, sandbox: str) -> tuple[float | None, str]:
    unit_dir = ROOT / "units" / unit
    data = unit_dir / "environment" / "data"
    mounts = [*bind(unit_dir, "/input", True), *bind(out, "/app/output"), *bind(out, "/output")]
    if data.is_dir():
        mounts += bind(data, "/app/data", True)
        for f in data.iterdir():
            if f.is_file():
                mounts += bind(f, f"/app/{f.name}", True)
    cmd = "cp -r /input/checks /tmp/checks && sed -i 's/\\r$//' /tmp/checks/test.sh && bash /tmp/checks/test.sh"
    _, log = docker(["run", "--rm", "--network=none", "-e", "OUTPUT_DIR=/app/output", "-e", "PYTHONDONTWRITEBYTECODE=1",
                     *mounts, sandbox, "bash", "-c", cmd], 900)
    rewards = re.findall(r"reward=([0-9.]+)", log)
    failed = ";".join(sorted(set(re.findall(r"^FAILED \S*::(\S+)", log, flags=re.M))))
    return (float(rewards[-1]) if rewards else None), failed


def summarize(rows: list[dict], arms: list[str], seed: int = 0) -> str:
    """Per-arm pass rate, then paired comparison against the first arm over the units that vary."""
    units = sorted({r["unit"] for r in rows})
    rate: dict[tuple[str, str], float] = {}  # (unit, arm) -> pass rate over repeats
    for u in units:
        for a in arms:
            got = [r["reward"] == 1.0 for r in rows if r["unit"] == u and r["arm"] == a]
            if got:
                rate[(u, a)] = sum(got) / len(got)
    lines = [f"{'unit':44}" + "".join(f"{a[:26]:>28}" for a in arms)]
    for u in units:
        lines.append(f"{u:44}" + "".join(f"{rate[(u, a)]:>28.2f}" if (u, a) in rate else f"{'-':>28}" for a in arms))
    base, rng = arms[0], random.Random(seed)
    for a in arms[1:]:
        paired = [u for u in units if (u, base) in rate and (u, a) in rate]
        diffs = [rate[(u, a)] - rate[(u, base)] for u in paired]
        informative = [d for d, u in zip(diffs, paired) if not (rate[(u, a)] == rate[(u, base)] in (0.0, 1.0))]
        if not diffs:
            continue
        mean = statistics.fmean(diffs)
        boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
        lines.append(f"\n{a} vs {base}: mean pass-rate change {mean:+.2f} over {len(diffs)} units "
                     f"(95% bootstrap CI {boots[124]:+.2f} to {boots[4874]:+.2f}); "
                     f"{len(informative)} units differ or are mixed, {len(diffs) - len(informative)} are identical "
                     f"in both arms (always pass or always fail)")
        lines.append("  better: " + (", ".join(u for u, d in zip(paired, diffs) if d > 0) or "none"))
        lines.append("  worse:  " + (", ".join(u for u, d in zip(paired, diffs) if d < 0) or "none"))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", required=True, help="train | valid | comma-separated unit names")
    ap.add_argument("--arms", default="none,all", help="comma-separated; the first is the baseline")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--image", default="t1-agent:dev")
    ap.add_argument("--sandbox", default="finance-bench-sandbox:latest")
    ap.add_argument("--out", required=True, help="results directory (resumable)")
    ap.add_argument("--agent-timeout", type=int, default=1800)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    units, arms = pick_units(args.units), args.arms.split(",")
    out_dir = pathlib.Path(args.out)
    results = out_dir / "results.jsonl"
    rows = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    done = {(r["unit"], r["arm"], r["rep"]) for r in rows}
    plan = [(u, a, k) for k in range(args.repeats) for u in units for a in arms if (u, a, k) not in done]
    print(f"{len(units)} units x {len(arms)} arms x {args.repeats} repeats: {len(plan)} runs to do "
          f"(up to {len(plan) * 23} model requests), {len(done)} already done")
    if args.dry_run:
        for u, a, k in plan[:12]:
            print(f"  {u} arm={a} rep={k}")
        return 0
    if not args.summary_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, (unit, arm, rep) in enumerate(plan, 1):
            t0 = time.monotonic()
            out = pathlib.Path(tempfile.mkdtemp(prefix="ab-out-"))
            trace = out_dir / "traces" / f"{unit}__{arm.replace('+', '_')}__{rep}"
            trace.mkdir(parents=True, exist_ok=True)
            code, log = run_agent(unit, arm, out, trace, args.env_file, args.image, args.agent_timeout)
            reward, failed = run_checker(unit, out, args.sandbox)
            skills = re.search(r"skills: (.*?) \(", log)
            row = {"unit": unit, "arm": arm, "rep": rep, "reward": reward if reward is not None else 0.0,
                   "checker_ran": reward is not None, "failed": failed, "agent_exit": code,
                   "skills_loaded": skills.group(1) if skills else "", "secs": round(time.monotonic() - t0)}
            rows.append(row)
            with results.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[{i}/{len(plan)}] {unit} arm={arm} rep={rep} reward={row['reward']} skills={row['skills_loaded']!r} "
                  f"{row['secs']}s", flush=True)
    rows = [r for r in rows if r["unit"] in units and r["arm"] in arms]
    print("\n" + summarize(rows, arms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
