# Agenthon Quant Agent

**NeurIPS 2026 Competition · Agenthon Track 1 (Coding) · 2nd-highest score on the Final set**

An LLM agent that solves quantitative-finance coding tasks, such as option pricing, VaR and expected shortfall,
backtests and yield curves, by writing and running Python in a sandbox. I built it solo (as team RizYL) for
[**Agenthon 2026**](https://www.agenthon.net/), a **NeurIPS 2026 competition**, in **Track 1 (Coding)**. It
reached the **second-highest score** on the hidden Final set: 0.1429, ranked 7th of 61 because teams on equal scores
were ordered by upload time ([leaderboard](https://www.agenthon.net/2026/results/)).

Every team had to use the same model (`nvidia/nemotron-3-super-120b-a12b`) with at most 25 requests per task.
Hidden tests check every number the agent saves, so the work was all in the harness around the model.

## What makes it work

- **The tool calls the model was trained on.** Native tool calls, with the tool names and argument keys from the
  model's training traces, and its own reasoning sent back each turn.
- **Rules enforced by the tools, not the prompt.** The model ignored most prompt rules but followed tool
  refusals, so scripts run automatically after every write and the tools offered narrow as the budget runs out.
- **Recovery when replies get cut.** Code from a reply cut at the token limit is kept, run and joined with the
  next part. A repeated error triggers a turn with deeper reasoning.
- **Checks before finishing.** Saved files are checked against what the task asks for, and the model's own
  scripts are linted for known finance slips, before `final_answer` is accepted.
- **Knowledge on demand.** BM25 retrieval loads the right skill notes for a task, along with about 150 tested
  numerical helpers (options, curves, GARCH, VaR/ES, copulas, ...).

The [archive](archive/README.md) shows how it got here: nine versions, each with its code, notes and score.

## Layout

| Path | What it is |
|---|---|
| `agent_smol/` | The agent as submitted: `solve.py` (the loop), `tools.py` (file/run tools), `t1_runner.py` (script runner that keeps state between runs), `support.py` (output checks and script lints), `retrieve.py` (skill retrieval) |
| `agent_smol/skills/` | Topic notes the model loads on demand (derivatives, risk, backtesting, fixed income, ...), many written as exact code lines |
| `agent_smol/helpers/` | Tested numerical helpers the model imports (GARCH, VaR/ES, IPCA, curves, options, ...) |
| `agent_smol/tests/` | Offline tests of the loop, tools, checks and helpers (no model calls) |
| `agent_smol/submission/` | Descriptor tooling and the steps to pack an upload (`SUBMIT.md`, `make_descriptor.py`); the sealed descriptors in `final/` (v09, as uploaded) and `dev/` (v08) |
| `archive/` | Every version 01-09 with its code, plus a changelog ([`archive/README.md`](archive/README.md)) and per-version notes in `archive/notes/` |
| `tools/` | Local testing on the practice units: parallel runner over the API keys, unit scorer, offline validators (see `tools/README.md`) |

Code comments often start with a variant tag such as `# 4_12:` or `# 7_18:`. These name the experiment that added
the line; the [archive changelog](archive/README.md) and its variant notes say what each one tried and why.

## Build and test

The image builds on the competition sandbox image `finance-bench-sandbox:latest` (built once from the competition
repo's `docker/sandbox.Dockerfile`). The Final submission was version 09, image `docker.io/yinloonkhor/t1-smol:v09`,
digest `sha256:706abe35d83efa9a650524ecc96d055ef36e9de1266003bb4d99cebb91f8951e`.

```bash
docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v09 agent_smol

# offline test suite (no model calls)
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W)/agent_smol:/agent" -w /agent --entrypoint python \
  yinloonkhor/t1-smol:v09 -m pytest -q -p no:cacheprovider tests
```

## Run one task

The model endpoint and token come from a `.env` file (never committed):

```
MODEL_ENDPOINT=...
MODEL_NAME=...
MODEL_TOKEN=...
```

```bash
MSYS_NO_PATHCONV=1 docker run --rm --env-file .env --read-only --tmpfs /tmp:rw,size=64m \
  -v "<path to unit>:/input:ro" -v "<empty output dir>:/app/output" \
  yinloonkhor/t1-smol:v09 solve --task-dir /input --out /app/output
```

## How it works

### Stack

| Piece | What I used | Why |
|---|---|---|
| Model | `nvidia/nemotron-3-super-120b-a12b` (the organisers' hosted endpoint, OpenAI-compatible API) | The only model allowed on Track 1 |
| Client | `openai` Python client, called directly | Full control of the request: tools, reasoning budget, retries |
| Agent loop | My own loop in `solve.py` (not smolagents' `ToolCallingAgent`) | Native tool-call history in the format the model was trained on; calls of one reply run in order |
| Notebook | smolagents' `LocalPythonExecutor` (`smolagents[openai]==1.26.0`) | A persistent, restricted Python session for looking at inputs and small calculations |
| Script runner | `t1_runner.py` | Runs the model's scripts in real Python and keeps their variables, so after an append only the new lines run |
| Retrieval | BM25 over the skill and helper texts (`retrieve.py`, offline, no embeddings) | Loads the right topic notes for a task in a few milliseconds |
| Base image | `finance-bench-sandbox:latest` (numpy, pandas, scipy, QuantLib, arch, ...) | The competition sandbox; the image adds only the agent's own files |

### The loop

- **Tools the model gets:** `write_file`, `append_file`, `edit_file`, `run_file`, `read_file`, `search_file`,
  `python` (notebook), `load_skill`, `load_helpers` and `final_answer`. Tool names and argument keys are translated
  to the ones the model was trained on (`write`, `edit`, `grep`, `finish`, `file_path`, ...).
- **Auto-run:** every write, append or edit of a `.py` script runs it straight away, so errors show while the new
  section is small.
- **Budget:** at most 25 requests per task, 4,000 output tokens per reply (thinking included) with an 800-token
  reasoning budget, 120 s per script run, and a watchdog that ends the run before the task's time cap.
- **Budget notes:** every request shows the requests and seconds left; reminders at 12, 6, 3 and 1 requests left;
  near the end only the write, run and finish tools are offered, and a last-chance `[Rescue]` note lists the variables a short
  save section can still write.
- **Context control:** tool results are cut to about 1,500 characters (keeping the tail of a traceback), and results
  older than five steps are shortened.

### When things go wrong

- **Text mode for cut replies:** a reply cut at the 4,000-token limit loses its tool call; its code is kept instead,
  run as it arrives, and joined with the next part on repeated lines (at most 4 parts in a row).
- **Salvage:** a cut `write_file` / `append_file` keeps its complete lines and asks the model to append the rest.
- **Repeated-error breaker:** the same error twice (or a held `final_answer`) triggers a deeper-reasoning turn
  (1,600 thinking tokens).
- **Error help:** lines around the failing line, where a timed-out script stopped, a likely out-of-memory diagnosis,
  and indentation repair for edits that match apart from indentation.
- **Retries:** requests refused for a transient reason (429, 5xx, dropped connection) are retried with growing waits.

### Checks before finishing (`support.py`)

- **Output checks:** each saved file is compared with what the task names: missing files, JSON keys and types against
  the task's example, CSV columns, empty or constant columns, placeholders, numbers saved as text, ranks, count
  ranges.
- **Script lints:** AST checks on the model's own scripts for known slips (lagged panels, shadowed names, EWMA means,
  return means in loss VaR, unscaled GARCH fits, ...).
- **Holding back `final_answer`:** a finish is refused at most twice, and only on a precise, verified problem, so a passing run is never
  sent round in circles.

### Knowledge the model loads

- **13 skill cards** (`skills/`): derivatives pricing, volatility surfaces, interest-rate models, curve construction,
  fixed income, credit and loss models, risk measurement, multivariate risk and portfolios, backtesting, event studies,
  SEC filings, numerical verification and spec compliance. Notes come from pass-vs-fail comparisons of practice runs,
  many written as exact code lines where the model ignored prose.
- **Tested helpers** (`helpers/`, about 150 functions): options and Greeks, curves and bonds, GARCH, VaR/ES and GPD
  tails, copulas, stochastic processes, realized volatility, regressions (including IPCA), performance metrics, FX
  and SEC-filing parsing.
- **Tests:** 464 offline tests (`agent_smol/tests/`) of the loop, tools, checks and helpers, with no model calls.

## Results

| Version | Development leaderboard | Final leaderboard |
|---|---|---|
| 02 | 0.2791 | |
| 03 | 0.2326 | |
| 04 | Failed on the platform (no score) | |
| 05 | 0.3605 | |
| 06 | 0.3721 | |
| 07 | not recorded | |
| 08 | not recorded | |
| 09 (Final) | | **0.1429** (second-highest score), rank 7 of 61 |

Final scores are pass@1 on the hidden Final set; the top score was 0.1786 (five teams tied on it), and teams on equal scores were ranked by upload time. Full results are on the
[Agenthon leaderboard](https://www.agenthon.net/2026/results/).

On the 86 public practice units, version 09 passes 60 by each unit's best recent run (a single run lands lower,
roughly 45-50 at normal model speed).

## Licence

MIT, see `LICENSE`.
