# 01 — OpenCode-style agent (archived 2026-10-03)

The first Track 1 agent: a hand-written tool loop modelled on OpenCode, run against the House model
(Nemotron-3-Super 120B-A12B). Archived when the team moved to a smolagents-based agent (`agent_smol/`).
The code is in [`01_opencode_style_agent/`](../01_opencode_style_agent/), unchanged except that its tests and
`skill_ab.py` now find the repo root by searching upward for `units/`.

## Design

- **Contract:** Docker image, `solve --task-dir /input --out /app/output`; standard library only (`urllib`).
- **Tool protocol:** Qwen3-Coder text format in the system prompt (no `tools` field). Calls are parsed from the
  reply or taken from the server's parsed `tool_calls`.
- **Tools:** `read` (numbered lines, offset hint), `write` (read-before-write, syntax check), `edit`
  (OpenCode replacer chain: exact, line-trimmed, block-anchor, whitespace-normalized, indentation-flexible,
  trimmed-boundary), `bash` (process-group kill on timeout, stdin closed, full tracebacks).
- **Endings:** a reply with no tool call; a bash command that only echoes a completion message; the request
  budget; the time cap. `AGENT_STYLE=plan` adds an explicit `finish` tool and call-by-call rules.
- **Budget:** at most 24 requests (House cap 25), 4,000 output tokens per reply, hard 600 s per unit,
  temperature 1.0, top_p 0.95, `low_effort`, reasoning budget 1,500.
- **Knowledge:** 6 offline skills (`skills/`), loaded by keyword; an environment note probed at start-up
  (library versions, removed APIs); a note on input columns that clash with pandas attributes.
- **Safety:** canary scrubbing of everything shown to the model and a canary sweep of the outputs at exit;
  grader files hidden from listings and refused (including globs and recursive commands); crash-proof loop;
  output restored when a failing command breaks it; diagnostics after edits (syntax, undefined names);
  output checks (unreadable JSON/CSV/parquet, NaN).

## Verification

- 89 offline tests (`tests/test_agent.py`), passing on Windows and in the sandbox image.
- Platform runtime profile (read-only root, uid 65534, 64 MiB noexec `/tmp`, PID and file limits): passes,
  with a scripted fake House endpoint, reward 1.0 on the exemplar.
- `conformance.sh` (hub starter pack), offline: 86/86 units exit 0, no crash (no deliverables without a model,
  as for any LLM agent).
- `qfbench2 card validate`, `manifest assert-public-safe`, `manifest verify` on the exemplar: OK.

## Results on the real model (exemplar `t1-EXAMPLE-bs-greeks-pde` only)

| Runs | Unit checker | Requests | Notes |
|---|---|---|---|
| 3 (first OpenCode version) | 3/3 pass | 23, 23, 23 | no edits; new file per fix |
| 3 (no-flooring skill line) | 3/3 pass | 23, 23, 22 | first self-finish, first edits |
| 3 (debug and first-principles playbooks) | 2/3 pass | 16, 23, 23 | first failure: PDE bugs plus a broken cross-check |
| 1 (no skills) | pass | 23 | echoes "Task completed" instead of stopping |
| 3 (crash-proofing, cap, restore, environment note) | 3/3 pass | 6, 24, 24 | one run shipped theta with the wrong sign |
| 1 (latest default style) | pass | 23 | strict check: exact |
| 1 (`AGENT_STYLE=plan`, no skills) | pass | 21 | strict check: exact; ended with `finish` |

- The exemplar's checker is weak (no theta check, loose bounds): an Opus review found a wrong Greek in 4 of
  13 passing outputs. `strict_check.py` compares an output with closed-form Black-Scholes.
- Almost every passing final output used closed-form Black-Scholes; the model's PDE attempts usually failed.

## Known weaknesses at archive time

- Nemotron makes one tool call per reply, so writing and running code costs two requests: runs mostly used the
  whole budget (median about 23 requests).
- Recurring failure modes: `row.T` read as a column, invented strict checks (exact 0 or 1 values treated as
  violations), inline `python -c` despite instructions, abandoned PDE solvers.
- Only one unit was ever run on the real model; no multi-unit evaluation.

## Why it was archived

A smolagents `CodeAgent` with the same task information solved the exemplar in 10 requests and 165 s against
21 requests and 326 s for this agent in plan style (one run each, no skills). smolagents writes and runs code in
one step. The next version builds on smolagents.

## How to use it

```bash
docker build -t t1-agent:dev archive/01_opencode_style_agent
python -m unittest discover -s archive/01_opencode_style_agent/tests
```
