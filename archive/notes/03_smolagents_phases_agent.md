# 03 — smolagents agent with harness phases, as submitted (archived 2026-10-05)

The third Track 1 agent: the smolagents agent of 02 with a harness that drives the run through phases and checks the
model's work. Submitted to CodaBench as image `docker.io/yinloonkhor/t1-smol` (tag `v03`), digest
`sha256:43aa8c5d131fbee3277fe447f41b6bc058ef41d9d1dca723c2c6609fbd74a786`, built 2026-10-05.
The code in [`03_smolagents_phases_agent/`](../03_smolagents_phases_agent/) was copied out of that image (`/agent`); it
equals `agent_smol/` at the time. `Dockerfile`, `tests/` and `submission/` (descriptor, the script that made it,
submission steps) come from `agent_smol/`. The packed `submission.zip` is not kept here (it carries the team claim).

## Design (what changed since 02)

- **Reply format:** a markdown ```` ```python ```` block (the mini-swe-agent style Nemotron trained on). Replies in
  other forms are converted and run: `<code>` tags, a bare or `python3` fence, JSON with a `"code"` field, code with
  no fence. A reply with no code is replaced in the history by its Thought line and one line saying what it was
  (never the reply itself, which the model copied), with a note naming the mistake. smolagents' JSON tool-call record
  is removed from the history. No stop strings are sent; an invented `Observation:` after the block is cut instead.
- **Phases, driven by the harness** from `run_file` calls and the output folder: UNDERSTAND (call 1: inspect, load,
  requirements as comments), BUILD (solve.py), VERIFY (a saved verify.py printing tagged lines `PASS [kind] ...` /
  `FAIL [kind] ...`; `[definition]`, `[route]` and `[sanity]` must all pass; the VERIFY instructions arrive once,
  uncut, with the task text again, the call-1 requirements and the loaded helper lists), one review of the checks
  themselves, FINISH. A `[Phase: ...]` line after every output says what to do next.
- **Finish gate:** `final_answer` is held (once per reason, twice in all) while outputs are missing, empty or shaped
  unlike the task's JSON example, while verify.py has not passed on the current outputs, while the checks have not
  been reviewed, or while the script that saved the outputs still holds a flagged numerical shortcut. No holds within
  150 s of the time cap.
- **Mechanical checks with notes:** empty outputs; saved JSON against the task's own JSON example; numerical
  shortcuts (a CDF built by cumulative sum, an integral cut at a finite bound, random draws inside `np.where`); resent
  code (a resent self-contained block is saved as solve.py, or verify.py for checks, and run from the file); measured
  cut-reply size; missing check kinds (asked for twice, then no longer required).
- **Session and scripts:** a long self-contained block that saves a named deliverable, or prints PASS/FAIL checks,
  runs as a script; a missing-variable note when a later block needs a variable such a script set; a watchdog ends
  the process at the hard time cap even inside a hung step.
- **Knowledge:** two-level skills and helpers as in 02; each domain skill now lists its helper groups when loaded;
  the load reminder repeats (at most 3 times) until something is loaded, and says a task's library limit applies to
  solve.py only. Helper texts state sign conventions (returns versus losses) and FX quote conventions.
- **Model settings:** temperature 1.0, top_p 0.95, `low_effort`, `reasoning_budget` 1,500 (top level and in the
  chat template), the harness seed where accepted, 24 requests, 4,000 output tokens per reply, hard 600 s per unit.
- **Tools:** `edit_file` also matches a block by its first and last lines (OpenCode's block anchor) and, when nothing
  matches, shows the closest region with line numbers; script logs are capped at 1 MB.

## Verification

- 167 offline tests (`tests/`), 18 skipped where QuantLib is missing, run in the agent image.
- The built image, with no code mounted, in the hardened profile (read-only root, uid 65534, 64 MiB `/tmp`), with a
  relayed model on the exemplar: the full loop ran (loading, scripts, edits, notes).
- Image pulled anonymously by digest from Docker Hub (HTTP 200); descriptor validated by the toolkit (v2.5.1).

## Results on the House model (Nemotron 3 Super) before submission

| Unit | Recent results | Notes |
|---|---|---|
| `t1-var-es-estimation` | 1.0, 1.0, 1.0 (last three runs) | earlier failures: draw order inside `np.where`, KDE CDF |
| `t1-cir-bond-pricing` | 1.0 in every Super run | |
| `t1-fx-forward-cross-rate` | 0.0, best run 1 failing test (USD net delta) | loose task definitions; the model skips loading on this task; cut and empty replies |

## Leaderboard result

| Submission | Score |
|---|---|
| v02 (`yinloonkhor/t1-smol:v02`) | 0.2791 |
| v03 (`yinloonkhor/t1-smol:v03`) | 0.2326 |

v03 scored below v02, although it passed all three training units it was tuned on.

## Known issues

- FX: the model rarely loads the skill or helpers (the task limits libraries), resends session code, and loses
  replies to the 4,000-token limit; USD net delta and spot delta depend on reading loose definitions.
- Only three training units were tested with the House model; behaviour on other task types is untested.
