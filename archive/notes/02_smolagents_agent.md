# 02 — smolagents agent, as submitted (archived 2026-10-04)

The second Track 1 agent: smolagents' CodeAgent run against the House model (Nemotron-3-Super 120B-A12B). This
is the version submitted to CodaBench as image `docker.io/yinloonkhor/t1-smol` (tag `v02`), digest
`sha256:095677801b468f07519a6aecbe6e936b0691a94e0b0bf50f7bdd97366a1b04f4`, built 2026-10-03.
The code in [`02_smolagents_agent/`](../02_smolagents_agent/) was copied out of that image (`/agent`), so it is
exactly what was submitted. The image holds no tests; `Dockerfile` and `submission/` (descriptor, the script that
made it, submission steps) come from `agent_smol/`. The packed `submission.zip` is not kept here.
Development continues in `agent_smol/`.

## Design

- **Contract:** Docker image, `solve --task-dir /input --out /app/output`.
- **Loop:** smolagents 1.26.0 CodeAgent. Each reply is `Thought:` plus one `<code>` block, run in smolagents'
  restricted session (variables persist between steps). Our own short system prompt with call-by-call rules
  replaces the stock one; no planning steps.
- **Tools in the session:** `run_file` (real Python, full traceback, `logs/run_N.log`, library frames
  collapsed), `edit_file` (exact match, then a loosened match), `open` (refuses the grader's files).
- **Knowledge in two levels:** one-line cards for 5 skills and 12 helper groups in the prompt; `load_skill` and
  `load_helpers` deliver the full text with the next observation (30k-character budget). Two always-on skills,
  numerical-verification and spec-compliance, are in the prompt in full.
- **Budget:** at most 24 requests (House cap 25), 4,000 output tokens per reply, hard 600 s per unit,
  temperature 1.0, top_p 0.95, `low_effort`, the harness seed sent where the route accepts it.
- **Harness notes:** steps left after every observation; observations cut to 1,500 characters (keeping the
  tail); a note after a reply cut at the token limit; for a session error, the code lines that mention the names
  in the error, with a hint to use `run_file`.
- **Finishing:** the first `final_answer` is accepted as it is; there is no check of the outputs before it.
- **Safety:** canary scrubbing of the task text and a canary sweep of the outputs at exit; a run never exits with
  a traceback.

## Results before submission

| Model | Unit | Result |
|---|---|---|
| Ultra 3 (harness check only) | 3 training units | passed when the route was not overloaded |
| Super (House model) | `t1-var-es-estimation`, 5 runs | 0 passes (KDE VaR, "standardized" t, ES < VaR rows, early finish) |

## Leaderboard result

| Submission | Score |
|---|---|
| v02 (`yinloonkhor/t1-smol:v02`) | 0.2791 |

## What came next (in `agent_smol/`, not in this version)

Phases (UNDERSTAND, BUILD, VERIFY with tagged checks and a review of the checks, FINISH) driven by the harness;
a deliverables check and a finish gate before `final_answer`; a load reminder after call 1; the failing statement
of a session error; long self-contained blocks run as scripts; markdown `python` code blocks and conversion of JSON and
other reply forms (Super had switched to JSON replies); removal of smolagents' tool-call record from the history.
