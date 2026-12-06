# 05 — skill families, as submitted (archived 2026-10-09)

The fifth Track 1 agent, variant 4_16 (see [`04_variants.md`](04_variants.md) for the path from 04).
Packed for upload as image `docker.io/yinloonkhor/t1-smol` (tag `v05`), digest
`sha256:04ccbd3aeb3d9cc361317d74172080165cb3b8ad7775fe9e819a933f4a940fab`, built and pushed 2026-10-09.
The code in [`05_skill_families/`](../05_skill_families/) matches the image's `/agent` file by file (36 files, checked by
hash); `tests/`, `strict_check.py` and `splits.json` are development files that are not in the image.
`submission/` holds the descriptor, the packed `submission.zip` (descriptor plus team claim, verified with toolkit
v2.5.1: descriptor seal, claim hash, team id and proof) and the steps.

## Design (what changed since 04)

- **Loop and harness** (4_1 to 4_15): the model's trained tool names (`write`, `edit`, `read`, `grep`,
  `stateful_python_code_exec`, `finish`), its reasoning sent back each turn, scripts run after every change through a
  runner that keeps their variables, budget notes and a finish phase, retries on 429/5xx, size and output checks.
- **Skills:** 13 (two always-on, five family skills, six specialists: volatility surfaces, rate models, curve
  construction, credit and loss models, multivariate risk and portfolios, event studies and tests). New text is kept
  out of the retrieval index; every formula was checked numerically and the files reviewed twice.
- **Retrieval:** BM25 over family skills with task boilerplate ignored; a clear or leading family loads (the
  runner-up is named), two close families both load, a specialist loads with its family or across families when it
  leads on its text and its card, and each loaded skill brings its helper groups (up to four). The right family
  loads for 85 of 86 practice units (41 in 4_15).
- **Helpers:** about 13 groups (options, fixed income, FX, risk, GARCH, realized volatility, processes, copulas,
  regression, performance, data, SEC); loss-space parametric VaR/ES, calendar annualised return and copulas at
  tau <= 0 added in 4_16.

## Results before submission

New units (12), one run each: 4 passes, 374 checks passed (4_14/4_15: 4 passes, 339; 4_12: 2, 324). A platform-
settings run of the built image on one unit exited 0 and wrote its outputs (the unit failed on a model slip: basis
points ignored, which earlier runs got right).

## Leaderboard result

| Submission | Score |
|---|---|
| v02 (`yinloonkhor/t1-smol:v02`) | 0.2791 |
| v03 (`yinloonkhor/t1-smol:v03`) | 0.2326 |
| v04 (`yinloonkhor/t1-smol:v04`) | Failed on the platform (no message; the zip and image checked out locally) |
| v05 (`yinloonkhor/t1-smol:v05`) | 0.3605 |
