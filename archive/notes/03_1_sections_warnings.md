# 3_1 — 03 with sections and warnings (variant of 03, not submitted; archived 2026-10-06)

The `agent_smol/` state after the 03 submission, kept when development went back to the 03 code to change one
thing at a time. Never built or submitted. The code is in [`03_1_sections_warnings/`](../03_1_sections_warnings/).

## Changes from 03

- **Prompt:** call 1 writes no solution code; compact-code rule (under 100 lines / 8,000 characters, "a compact
  solution is 30 to 80 lines"); BUILD section by section (`"w"`, then `"a"`, run after each; fix with `edit_file`);
  verify.py under 8,000 characters with one `check(kind, ok, what)` helper; missing outputs appended, not rewritten;
  `[Warning: ...]` labels on notes, explained in the system prompt, with a pointer at the start of the phase line;
  real input paths in the task message and the call-1 example; "Done means" and FINISH wording.
- **Harness:** resend saving removed (note only); long blocks kept as `solve.py` or `verify.py` by what their run
  did; rescued load calls; reviewer fixes (shared cap of 3 holds, missing-kind notices per verify run, review
  cannot be skipped, shortcut hold cleared by a comment quoting the task, empty lists not flagged).
- **Skills:** FX two-leg exposure per currency (USD included); two "assert" lines changed to "print" / "verify.py
  checks".
- Tried and removed again: keeping the code of a cut reply; a call-1 build plan tracked by the harness.

## Results on the House model (`t1-fx-forward-cross-rate`, one run each)

| Variant | Checks passed | Notes |
|---|---|---|
| compact code, call-1 rule, verify size rule, build plan | 29/37 | call 1 clean, outputs at request 6; full rewrites to add 6 missing sections |
| + sections, append, warnings, real paths | 14/37 | call-1 rule ignored; ten resends in a row in the session; warnings on every output |

For comparison, 03 unchanged: 36/37 (R11), 28/37 (rerun). No FX run passed (reward needs 37/37).

## Lessons

- Single runs vary by about ±10 checks on this unit; one run cannot rank two versions.
- Prompt rules on code size were not followed; Nemotron 3 Super was trained with 16k–32k output tokens.
- Notes inside the observation were mostly ignored (load reminder followed 2 of 9 times, resend note 11 of 32);
  the phase line at the end was followed more often.
