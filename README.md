# Agenthon Quant Agent

**NeurIPS 2026 Competition · Agenthon Track 1 (Coding) · 2nd-highest score on the Final set**

An LLM agent that solves quantitative-finance coding tasks, such as option pricing, VaR, backtests and yield curves,
by writing and running Python in a sandbox. I built it solo (as team RizYL) for
[**Agenthon 2026**](https://www.agenthon.net/), a **NeurIPS 2026 competition** on verifiable AI for quantitative
finance. It reached the **second-highest score** on the hidden Final set: 0.1429, ranked 7th of 61 because ties were
ordered by upload time ([leaderboard](https://www.agenthon.net/2026/results/)).

Hidden tests grade every output, and a task counts only if every check passes, so scores are low across the board
(the top was 0.1786). Every team used the same model (`nvidia/nemotron-3-super-120b-a12b`) under tight limits: at
most **25 requests per task**, **4,000 output tokens per reply** (reasoning included) and a **time cap per task**. A reply that
hits the token limit is cut off mid-code, so much of the work was making the harness get the most out of that
budget.

## What makes it work

```mermaid
flowchart LR
    A[Task] --> B[Retrieve skill notes<br/>and helpers]
    B --> C[Write a script<br/>section]
    C --> D[Run it automatically]
    D -->|error or more to do| C
    D --> E[Check outputs<br/>and lint scripts]
    E -->|problem found| C
    E --> F[final_answer]
```

- **The tool calls the model was trained on.** Native tool calls with the tool names from the model's training
  traces, and its reasoning sent back each turn.
- **Rules enforced by the tools, not the prompt.** The model ignored most prompt rules but followed tool refusals,
  so scripts run after every write and the tools narrow as the budget runs out.
- **Recovery when replies get cut.** Code from a reply cut at the token limit is kept, run and joined with the next
  part; a repeated error triggers a deeper-reasoning turn.
- **Verifying before finishing.** Saved files are checked against the task's spec and the model's scripts are linted
  for known finance slips before `final_answer` is accepted.
- **Knowledge on demand.** BM25 retrieval loads the right skill notes, plus about 150 tested numerical helpers
  (options, curves, GARCH, VaR/ES, copulas, ...).

The [archive](archive/README.md) shows how it got here: nine versions, each with its code, notes and score.

## Layout

| Path | What it is |
|---|---|
| `agent_smol/` | The agent: `solve.py` (loop), `tools.py` (file and run tools), `t1_runner.py` (stateful script runner), `support.py` (output checks and lints), `retrieve.py` (skill retrieval) |
| `agent_smol/skills/` | 13 skill cards the model loads on demand |
| `agent_smol/helpers/` | Tested numerical helpers the model imports |
| `agent_smol/tests/` | 464 offline tests (no model calls) |
| `agent_smol/submission/` | Descriptor tooling and upload steps |
| `archive/` | Every version 01-09 with code, notes and a [changelog](archive/README.md) |
| `tools/` | Local testing on the practice units (see `tools/README.md`) |

Code comments tagged like `# 4_12:` name the experiment that added the line; see the archive notes.

## Build and run

The image builds on the competition sandbox image `finance-bench-sandbox:latest` (from the competition repo's
`docker/sandbox.Dockerfile`). The Final submission was `docker.io/yinloonkhor/t1-smol:v09`.

```bash
docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v09 agent_smol

# offline tests
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W)/agent_smol:/agent" -w /agent --entrypoint python \
  yinloonkhor/t1-smol:v09 -m pytest -q -p no:cacheprovider tests

# one task (MODEL_ENDPOINT, MODEL_NAME and MODEL_TOKEN in .env)
MSYS_NO_PATHCONV=1 docker run --rm --env-file .env --read-only --tmpfs /tmp:rw,size=64m \
  -v "<path to unit>:/input:ro" -v "<empty output dir>:/app/output" \
  yinloonkhor/t1-smol:v09 solve --task-dir /input --out /app/output
```

## How it works

| Piece | What I used | Why |
|---|---|---|
| Model | `nvidia/nemotron-3-super-120b-a12b` via the organisers' OpenAI-compatible endpoint | The only model allowed on Track 1 |
| Agent loop | My own loop in `solve.py` on the `openai` client | Native tool-call history in the format the model was trained on |
| Notebook | smolagents' `LocalPythonExecutor` | A persistent Python session for looking at inputs |
| Script runner | `t1_runner.py` | Keeps script variables between runs, so after an append only the new lines run |
| Retrieval | BM25 over skill and helper texts | Picks the right notes in milliseconds, offline |

- **Budget:** 25 requests per task, 4,000 output tokens per reply (800 for reasoning), 120 s per script run, and a
  watchdog before the time cap. Reminders count down the requests left; near the end only write, run and finish
  are offered.
- **Recovery:** cut replies are salvaged, errors come with the lines around the failing one, edits that differ only
  in indentation are repaired, and transient API errors are retried.
- **Checks:** missing files, JSON keys and types against the task's example, CSV columns, empty or constant columns,
  placeholders and numbers saved as text; AST lints catch slips like lagged panels or unscaled GARCH fits.
  `final_answer` is held back at most twice, and only on a verified problem.
- **Knowledge:** skill cards cover derivatives, volatility surfaces, rates, curves, fixed income, credit, risk,
  portfolios, backtesting, event studies and SEC filings, many written as exact code lines after pass-vs-fail
  comparisons of practice runs.

## Results

| Version | Development set | Final set |
|---|---|---|
| 02 | 0.2791 | |
| 03 | 0.2326 | |
| 05 | 0.3605 | |
| 06 | 0.3721 | |
| 09 (Final) | | **0.1429** (second-highest score), rank 7 of 61 |

Only 09 was scored on the hidden Final set, which is harder, so its score is not comparable with the Development
scores. On the 86 public practice units, 09 passes 60 by each unit's best run (45-50 in a single run).

## Licence

MIT, see `LICENSE`.
