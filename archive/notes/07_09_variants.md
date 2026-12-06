# Variants from 07 to 09

Variants after a submitted version take that version's number (renamed 14 Oct: the old 6_4..6_12 are 7_1..7_9).
Only the submitted versions are kept as folders; this file records the steps between them.

| Variant | Change |
|---|---|
| 6_3 | = **07** (submitted) |
| 7_1..7_4 | (old 6_4..6_7) previews, read results, real input paths, placeholder/constant-column checks |
| 7_5 | (old 6_8) = **08**: Final limits (25 requests, card timeout capped at 1,200 s) |
| 7_6 | text mode after cut replies |
| 7_7 | text mode: fence-free extraction, whole cut blocks, main-script target; 2 lints |
| 7_8 | repeated-error breaker, save-early note, exact-spec checks, OU and backtest-lint notes |
| 7_9 | convention notes; checkpoint check repaired |
| 7_10 | no core dumps at script timeouts |
| 7_11 | text parts run as they arrive, chain cap 4, read widening; notes and rank/text-number checks; deep reasoning on plan, repeated error and hold |
| 7_12 | deep budget 1,600; a code block in a reply without a tool call is used as code |
| 7_13 | without the deep plan turn on request 1 (it cut 7 first replies) |
| 7_14 | conventions.json ledger — **rejected** |
| 7_15 | notes from pass-vs-fail diffs of 20 coin-flip units; PYTHONPATH for model-started scripts |
| 7_16 | notes for 23 more flaky units; text-mode overlap join |
| 7_17 | 8 one-line near-miss notes |
| 7_18 | module-level `import ast` (script lints had crashed in ~60% of runs since 7_9); loop-round notes on 46 failures |
| 7_19 | round-2 notes as exact code lines (17 units) |
| 7_20 | round-3 exact-code notes (10 units, 9 confirmed offline) |
| 7_21 | error context lines and edit re-indent repair (harness); round-4 exact-code and speed notes |
| 7_22 | runner skips big arrays before pickling; round-5 notes (12 units) |
| 7_23 | round-6 notes (dcc, residual-momentum, stable-residual, fx-forward, mc-greek, 13f) |
| 7_24 | helper defaults + files-saved line + section-per-file note for 7+ outputs — harness part **not shipped** |
| 7_25 | = **09**: 7_23 + the helper defaults (lexicon_score, ipca_als) and an exact sentiment call line |
