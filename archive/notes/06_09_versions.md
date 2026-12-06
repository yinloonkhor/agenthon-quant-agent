# 06 to 09 — versions after the skill-families agent (05)

Each folder holds the code as built into the image; packed zips are kept out of git (they carry the team claim).
Image repository: `docker.io/yinloonkhor/t1-smol`.

| Version | Variant | Image tag, digest | Status | Score |
|---|---|---|---|---|
| 06 `06_spec_audit/` | 5_12 | `v06`, `sha256:18ee53aaf707…` | uploaded (Dev) ~12 Oct 00:00 UTC+8 | **0.3721** |
| 07 `07_checks_holds/` | 6_3 | `v07`, `sha256:4dc695c3bc61…` | uploaded (Dev) 12 Oct | pending |
| 08 `08_final_limits/` | 6_8 = 7_5 | `v08`, `sha256:8ef9a032df88…` | Dev zip uploaded 13 Oct; Final zip packed, not uploaded | — |
| 09 `09_final_7_25/` | 7_25 | `v09`, `sha256:706abe35d83e…` | **Final submission** (packed 15 Oct, uploaded 15 Oct 16:10 UTC) | **Final 0.1429**, rank 7 of 61 |

## 06 — spec audit (variants 5_1 to 5_12)
05's loop plus a spec audit of the saved files and lints of the agent's own scripts that hold `final_answer` once
on a clear mismatch, notes written from the model's own past mistakes, more tested helpers (Hull-White, SVI,
compound-Poisson FFT, finite-difference American options) and a 38k load budget.

## 07 — checks and holds (variants 6_1 to 6_3)
More output checks with a second hold for problems not held before, and VaR/confidence-level checks.

## 08 — Final limits (variants 6_4 to 6_8)
Richer input previews, whole read results, writes kept when they fit, real input paths, checks for placeholder and
constant columns, generator and snapshot consistency, resampling ties, stated count ranges and arch scaling, and the
Final's limits: 25 requests per unit, the card's `timeout_sec` capped at 1,200 s.

## 09 — Final (variants 7_6 to 7_25)
See [`07_09_variants.md`](07_09_variants.md) for each step. In short, 08 plus:
- **Text mode** for replies cut at the 4,000-token limit (code sent as plain text is kept, run as it arrives, joined
  on repeated lines, capped at 4 parts), a code block in a reply without a tool call used as code.
- A **repeated-error breaker** with a deeper-reasoning turn after the same error or a held `final_answer`, error
  context lines around a failing line, indentation repair for refused edits, wider re-reads, a save-early note.
- **Script lints restored**: a missing module-level `import ast` had silently disabled them in ~60% of runs since 7_9.
- No core dumps at script timeouts (each wrote a full process dump to the host), PYTHONPATH for scripts the model
  starts itself, big arrays skipped before the runner pickles them.
- Exact-spec output checks (keys, columns, ranks, numbers saved as text or JSON strings).
- **Skill notes from six rounds of pass-vs-fail analysis** of failing practice units, many rewritten as exact code
  lines after the model ignored prose it had loaded; helper defaults matching the task authors' conventions for
  word-list sentiment (net whole-word count) and IPCA (seeded start with unit-length columns).

Practice results (86 public units): 7_9 37, 7_12 33, 7_13 33, 7_16 41 per full run; 09 (7_25) passes 60 by each
unit's best recent run (a single run lands lower, roughly 45-50 at normal model speed). The model API ran at 30-45
tokens/s instead of 80-100 from midday 15 Oct, which pushed big tasks into the time cap in the last rounds.

Rejected along the way: a deep "plan" first turn (cut the first reply), a conventions.json ledger (ignored by the
model, its value check misfired), and a section-per-file instruction for tasks with 7+ outputs (no gain in one run).
