# Variants of 04 (4_1 to 4_12), not submitted

Submitted versions are numbered 01, 02, 03, 04. Everything tried after 04 is a variant 4_N, kept in the session
scratchpad (`agent_4_N/`), not in the repo. Clean them up once a version is finalised and submitted.

Runs use the House model (Nemotron 3 Super), one run per row unless stated. Train: 12 units (inspect failures in
detail). Valid: 8 units (compare versions by pass/fail only). From 2026-10-08 the test split is no longer held out
(the protocol was changed); it was used in the coverage audit below.

## What each variant changed

| Variant | Built from | Changes |
|---|---|---|
| 4_1 | 04 | `search_file` tool; missing named files listed in task order; JSON output compared with the task's JSON example; tool results older than 5 steps shortened; refusal and cut notes state the script's lines |
| 4_2 | 4_1 | `<EFFICIENCY>` prompt section and a per-tool list; nudges inside the last tool result instead of new user messages; per-reply token logging; `force_nonempty_content` |
| 4_3 | 4_1 (+ 4_2's logging) | Budget notes at 12/6/3/1 requests left; finish phase (last 3 requests: write, edit, run, final_answer only); reasoning budget 800 (was 1,500); script outline after writes; reads of an unchanged own script answered with the outline; CSV NaN check only for columns with no value at all (tasks require NaN in some rows; 04 chased them for ~20 requests on three passing units); "call final_answer now" note; write cap 8,000 characters and overwrites allowed; output names found in subheadings (4 of 12 train tasks); JSON examples with masked digits (`0.0XXXXXX`) parsed; ten prompt/skill contradictions fixed |
| 4_4 | 4_3 | Scripts run after every write, append and edit unless `run=false` (the model left `run` out of 88 of 91 calls; 52 of 229 requests were separate `run_file` calls); overwrite only after a failed run; no `write_file` after 2 cut replies in a row; helper use and helper errors logged |
| 4_5 | 4_4 | Overwrites always allowed again (4_4's rule refused SMA's rewrite 4 times); helper `fixed_income.bootstrap_par_curve_gaps` (par curves with gaps, zero rates interpolated) |
| 4_6 | 4_5 | A script run ends at least 20 s before the watchdog; `ACT/365` read as days / 365 in `year_fraction`; dev-only trace (`AGENT_TRACE_DIR`) of messages and scripts |
| 4_7 | 4_6 | The model's reasoning (`reasoning_content`) sent back with each assistant turn. Until 4_6 the history held only content, so the chat template showed every earlier step as `<think></think>` + content (NVIDIA's template, NeMo-Skills' tool loop and Super's RL all keep it within an episode) |
| 4_8 | 4_7 | Tool names and argument keys the model was trained on, translated at the boundary: `write(file_path, content)`, `edit(file_path, old_string, new_string)`, `read`, `grep`, `stateful_python_code_exec(code)`, `finish(message)`; old names still accepted; logs keep internal names |
| 4_9 | 4_8 | Edits that match apart from indentation are shifted to the file's indent; a timed-out script reports where it was (faulthandler) and its last printed lines; no user-role nudge after a reply without a tool call (the note replaces the last tool result's reminder, so earlier reasoning is not dropped by the template); reasoning sent as both `reasoning_content` and `reasoning`; helper fixes (`fx_forward` base/quote roles and signed legs, a bill shorter than one coupon period in the gap bootstrap, return values on helper cards) |
| 4_10 | 4_9 | Shorter OpenHands-style system prompt (about 3,000 tokens instead of 5,800) and one short always-on skill instead of the two long ones; 30/360 US. **Worse** (see results); not kept |
| 4_11 | 4_9 | 30/360 US (SIA, with end-of-February rules) in `year_fraction` only |
| 4_12 | 4_11 | About 40 helper functions and four skill paragraphs from a coverage audit of all 86 practice units (below); existing defaults unchanged; new skill paragraphs marked `noindex` so they do not change which skill BM25 preloads; convention spellings `30/360_US` and `compounding="semiannual"` accepted |
| 4_13 | 4_12 | Fixes from traces of three new units (stable-residual, evt-pot-var, intraday-volume) |
| 4_14 | 4_13 | Scripts run through `t1_runner.py`, which keeps their variables between runs (cloudpickle): after an append only the new lines run, with a fallback to the whole script when that is not safe |
| 4_15 | 4_14 | A request refused for a transient reason (429, 5xx, dropped connection) is retried after a wait (5, 15, 30 s; at most 90 s, keeping 120 s in reserve) instead of ending the unit |
| 4_16 | 4_15 | **Submitted as 05.** Harness: `<object>` placeholders in output examples, a diagnosis for scripts killed for memory, re-indented edits, runner size caps. Six specialist skills (volatility surfaces, rate models, curve construction, credit and loss models, multivariate risk and portfolios, event studies and tests) under their family skills; retrieval ignores task boilerplate words, loads both of two close families, loads a leading family and names the runner-up, lets a specialist that leads on its text and card load across families, and brings each skill's helper groups. Skill content from two coverage audits of all 86 units, two review passes, every formula checked numerically; helper fixes (copula tau <= 0, calendar annualised return, `space="losses"` for parametric VaR/ES, listing sentences) |

## Results

Train (12 units): passes / checks passed / seconds

| Version | Passes | Checks | Seconds | Cut replies |
|---|---|---|---|---|
| 02 | 5 | 197 | 2,559 | |
| 04 | 4 | 249 | 2,608 | |
| 4_1 | 6 | 264 | 2,683 | |
| 4_3 | 6 | 286 | 3,376 | |
| 4_4 | 6 | 265 | 3,460 | |
| 4_5 runs 1, 2 | 6, 4 | 313, 287 | 3,680, 3,169 | 29, 16 |
| 4_7 runs 1, 2 | 5, 5 | 284, 287 | 2,200, 2,132 | 9, 9 |
| 4_8 runs 1, 2 | 5, 6 | 305, 351 | 2,803, 2,134 | 19, 6 |
| 4_9 runs 1, 2 | 6, 6 | 327, 361 | 2,318, 1,725 | 7, 4 |
| 4_10 runs 1, 2 | 5, 6 | 229, 279 | 2,165, 2,367 | 26, 19 |
| 4_12 runs 1, 2 | 6, 6 | 370, 315 | 2,926, 2,752 | 8, 6 |

Valid (8 units), three runs each

| Version | Passes per run | Total passes | Checks | Seconds |
|---|---|---|---|---|
| 04 (runs 1-2 as 3_11) | 5, 5, 3 | 13 | 674 | 4,035 |
| 4_6 | 3, 5, 5 | 13 | 798 | 3,414 |

**Baselines:** 4_6 after 04 (equal passes on valid, +124 checks, 15% less time). Then 4_9 (6 passes in both train
runs, average 344 checks, fewest cut replies). Then 4_12 (same passes and checks as 4_9 on train, much wider helper
coverage for unseen tasks).

New units (12, the test split, which is no longer held out), one run each

| Version | Passes | Checks passed |
|---|---|---|
| 4_9 | 2 | 257 |
| 4_12 | 2 | 324 |
| 4_13 | 4 | 289 |
| 4_14 + 4_15 (reruns of units ended by 429s) | 4 | 339 |
| 4_16 | 4 | 374 |

Retrieval (offline, BM25): the right skill family loaded in 41 of 86 units in 4_15 and 85 of 86 in 4_16 (no unit
without a skill); on synthetic tasks outside the 86, 9/20 and 10/15 in 4_15 against 20/20 and 15/15 in 4_16 (14/15
before the last card edit). After 4_16's failure analysis, a rerun of five units showed each fix working where the
model applied it (date bounds, loss-space VaR, forward targets) while other units moved by fresh slips.

**Leaderboard:** 02 0.2791, 03 0.2326, 05 (= 4_16) 0.3605. 04 was marked Failed on CodaBench with no message; the zip, team claim,
image (public, amd64, no `VOLUME`), proxy use and container settings all check out locally, so the cause is most
likely on the platform side (a Failed upload uses no attempt).

## What the trace analysis showed (4_6 to 4_8, train)

- 4_8's best single results (FX 35/37, American option 45/54) were luck: within each version scores swung as much
  as between versions (FX 35 vs 0 in 4_8). The tool names did not cause them.
- What decided scores in every version: outputs saved late or never (a crash, a timeout or an own `assert` before
  the save), edit loops from indentation drift, size refusals of complete content, slow loops at the 120 s limit
  with no clue where they were stuck, and helper gaps (`fx_forward` rate roles, bills, return shapes).
- Sending reasoning back (4_7) cut time by about a third and cut replies from 16-29 to 9 per run at equal score.

## Coverage audit (4_12)

Four agents rated every unit's needs (methods and graded conventions) against the helpers and skills: about 15 of
86 fully covered, about half partial, about a fifth with large gaps (heavy numerics: Hull-White trees,
cross-currency curves, Heston and Dupire, DCC). Helpers that misled were fixed (`year_fraction` timestamps and
ACT/365.25, `ou_fit` options, an arch-style GARCH backcast, `kirk_spread` takes forwards, point key-rate bumps, EWMA
alpha vs lambda). Recurring gaps got general helpers (PCA, cross-sectional z-scores, quantile buckets, rank IC, GRS,
EWMA covariance and Euler contributions, age-weighted VaR, Hill and GPD fits, OU moments with jumps, correlated
normals, EMA, session filter and resampling, curve interpolation, business days, implied FX rates, parity forward)
and skill paragraphs (trade ledger, Monte Carlo draws, discrete dividends, arch GARCH, maximum likelihood fits).
The heavy machinery was left out. Helper use measured over 136 train unit-runs: scripts imported a helper in 41%,
mostly fixed income, regression and options; risk and performance helpers were loaded but rarely imported.

## Lessons

- Super ignores prompt rules but follows tool refusals and the tool list it is given: enforce in the tools.
- The model uses all 24 requests whatever is freed; fewer requests per action shows as more verification, not as
  earlier finishing. Time matters only at the 600 s cap.
- A harness check that flags something the task requires (NaN cells) costs more than it saves.
- A cut reply never reaches the harness, so a refusal cannot act on it; only the tool list offered beforehand can.
- Helpers are used when they fit (the gap bootstrap was used in every zero-coupon and yield-curve run) and cost
  requests when they refuse a common case (`ACT/365`, `30/360_US`, `compounding="semiannual"`).
- Single runs swing by 20+ checks per unit and 2 passes per 8 units: compare versions over several runs.
- Read the model's chat template: our loop dropped the reasoning every turn, and user-role nudges drop it again.
- A shorter, cleaner prompt was worse (4_10): concrete examples ("write part 1 now, append part 2 next") and the
  always-on numerical guidance matter on the hard units (American option 46-50/54 fell to 0; cuts rose 4x).
- Adding helper or skill text changes BM25 picks: compare picks on all units and against hand labels before
  accepting; added skill text can be kept out of the index.
- Retrieval coverage matters more than more skill text: in 4_15 54 of 86 units loaded no skill. Measure picks on
  every unit against labels, and on synthetic tasks written outside the practice set, before keeping a change.
- Most remaining failures are model slips on explicit instructions (units, sorting, clamps, signs); a skill line
  fixes one only when the model applies it, and single runs swing by 10-40 checks per unit.
