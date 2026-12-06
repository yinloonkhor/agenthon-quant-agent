# 04 — tool-calling hybrid, as submitted (archived 2026-10-07)

The fourth Track 1 agent, built from variant 3_11 (see [`03_variants.md`](03_variants.md) for the path from 03).
Submitted as image `docker.io/yinloonkhor/t1-smol` (tag `v04`), digest
`sha256:98862fff9fd8e31d374458fb5ac8186299e42e0a314a968a1cb6e0ccca9d3f06`, built 2026-10-07.
The code in [`04_tool_calling_hybrid/`](../04_tool_calling_hybrid/) matches the image's `/agent` file by file (checked
by hash); `tests/` and `strict_check.py` are development files that are not in the image. `submission/` holds the
descriptor and the steps; the packed `submission.zip` (with the team claim) is not kept here.

## Design (what changed since 03)

- **Loop:** our own loop on the `openai` client with **native tool calls** (the format of the agent harnesses in
  Nemotron 3 Super's training traces), instead of smolagents' code-in-text CodeAgent. One tool call per action; calls
  in a reply run in order. 24 requests, 4,000 output tokens per reply, `low_effort` and a reasoning budget of 1,500,
  temperature 1.0, top_p 0.95.
- **Tools:** `write_file`, `append_file`, `edit_file` (each with `run=true` to run the script in the same call),
  `run_file`, `read_file`, a `python` notebook (smolagents' restricted session; variables persist) for looking at the
  inputs, `load_skill`, `load_helpers`, `final_answer`.
- **Rhythm enforced in the tools, not the prompt:** an existing script is never overwritten (edit or append);
  `edit_file` matches exactly or leniently, refuses only an edit that breaks a file that parsed before, and shows the
  edited region; a write over 6,000 characters is refused with how to split it; scripts are refused in the output
  folder; a section added without running is pointed out.
- **Tolerant arguments:** clear aliases are mapped (`code`/`contents`/`text` to `content`, `file_path` to `path`,
  `old_str`/`new_str`), unknown fields are dropped and named, fields that would change the meaning are refused.
- **Harness messages** go last, in one `<system-reminder>`: requests left, load reminder, the lost-call note after a
  cut, output checks after any change (named files missing, files that do not open, NaN or empty values), the
  named-file count after a run that saved nothing and when few requests remain. `final_answer` is held once if a
  named file is missing or unreadable.
- **Knowledge:** skills rewritten as short processes (pin down conventions, build order, helper map, checks, traps);
  BM25 picks the skill (only when clearly best) and helper groups, delivered with the output of call 1.
- **Input paths** in full in the task message. **Hard watchdog** ends the process 15 s before the 600 s cap.

## Results before submission (8 validation units, House model)

| Version | Run 1 | Run 2 |
|---|---|---|
| 02 | 4 passes, 144 of 352 checks | — |
| 3_6 (notebook, 03 line) | 3 passes, 257 checks | — |
| 3_8 (hybrid before the tool fixes) | 5 passes, 235 checks | 3 passes, 139 checks |
| **04 (= 3_11)** | 5 passes, 149 checks | 5 passes, 266 checks |

Passing in both 04 runs: digital barrier, interest-rate cap/floor, cross-sectional momentum, copula fitting,
variance swap. Weak: fama-french (100/101 or 0), standard VaR methods (7-27 of 42), FX carry (15-18 of 45 in these runs: 13 output
files, too large for 24 requests at the model's pace).

## Test split (one run, 2026-10-07; the submitted image as built)

The 8 held-out test units, run once after submission as the split protocol allows. Totals only: per the protocol the
failures are not opened and never used to decide changes.

| Unit | Result |
|---|---|
| asian-option-levy-curran | PASS 25/25 |
| merton-jump-diffusion | PASS 28/28 |
| hull-white-swaption | fail 12/81 |
| swap-curve-bootstrap-ois | fail 0/19 |
| ewma-portfolio-risk-decomposition | fail 0/27 |
| bollinger-backtest-aapl | fail 0/35 |
| double-sort | fail 1/19 |
| brinson-sector-attribution | fail 12/42 |
| **Total** | **2 of 8 passed, 78 of 276 checks** |

Against 5 of 8 on the validation units: the validation set was used for every decision since 03, so part of that
score is tuning. Later candidates get one test run each, to compare with this baseline.

## Leaderboard result

| Submission | Score |
|---|---|
| v02 | 0.2791 |
| v03 | 0.2326 |
| v04 | Failed on CodaBench, no score (see `04_variants.md`) |
