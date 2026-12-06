# tools — local testing on the practice units

These need the competition repo next to this one (its `units/` and a `.env` with `MODEL_ENDPOINT`, `MODEL_NAME` and
`MODEL_TOKEN` / `MODEL_TOKEN2` / `MODEL_TOKEN3`), plus two local images:

```bash
docker build -t finance-bench-sandbox:latest -f docker/sandbox.Dockerfile .   # in the competition repo, once
docker build --platform linux/amd64 -t t1-smol:dev agent_smol                 # here: the runtime for local runs
```

| Tool | What it does | Model calls |
|---|---|---|
| `run_units.sh` | Runs the agent on a list of units in parallel, each stream on its own key, and scores each unit | yes |
| `check_unit.ps1` | Scores one unit's saved outputs with that unit's own checks (as the platform does) | no |
| `validate_checks.py` | Compares a changed `support.py` with an older one over past outputs: new holds on passing runs? | no |
| `validate_lints.py` | Counts how often the script lints fire on passing vs failing past runs | no |
| `merge_lines.py` | Three-way merge for files extended on two branches in parallel (e.g. skill notes) | no |
| `speed_probe.py` | One request per key to measure the API's tokens/s | 3 requests |

## Typical loop

```bash
export T1_REPO=../track1-coding-public   # the competition repo
# 1. run (here: 3 keys x 2 streams = 6 units at a time)
TAG=r1 UNITS="t1-zero-coupon-bootstrapping t1-smith-tail-index t1-bs-greeks-pde" bash tools/run_units.sh
# 2. read runs/r1/summary.txt, runs/r1/<unit>.log and runs/r1/trace-<unit>/ for the failures
# 3. after changing support.py, check it never holds a passing run
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/w" -v "$(cygpath -m $T1_REPO)/units:/units:ro" -w /w \
  --entrypoint python t1-smol:dev tools/validate_checks.py --new agent_smol --old ../older_agent --runs runs
```

## Lessons from running these

- **At most 6 streams** (2 per key) on a 16 GB machine: more overflowed WSL's memory and its swap filled C:.
- Keep C: above a few GB: a full disk hung Docker for hours. `run_units.sh` waits while C: is low (`MIN_FREE_MB`) and
  deletes WSL crash dumps between units.
- One run of a unit is a coin flip for about 20 units (temperature 1.0): judge a change on several units or repeats,
  and check the API speed (`speed_probe.py`) first, since a slow API pushes big tasks into the time cap.
- Score with `check_unit.ps1`, never by eye: a unit passes only if every test passes.
