# Variants of 03 (3_1 to 3_8), not submitted

Submitted versions are numbered 01, 02, 03 (and 04 for the next submission). Everything tried after 03 is a variant
3_N. Variants are working material: clean them up once a version is finalised and submitted.

Results are on the 8 validation units (one run each unless stated), with the House model (Nemotron 3 Super).
For reference: v02 4 passes / 144 of 352 checks (leaderboard 0.2791); v03 2 passes / 144 (leaderboard 0.2326).

| Variant | What it is | Code | Result |
|---|---|---|---|
| 3_1 | 03 + build in sections, `[Warning: ...]` notes, real input paths, compact-code rule, call 1 without solution code | `03_1_sections_warnings/` (note: `03_1_sections_warnings.md`) | FX forward cross-rate only: 29/37, 14/37 |
| 3_2 | 03 + closing `<system-reminder>` + a short-code example | `03_2_reminder_example/` | FX forward cross-rate only: 33/37, 22/37 |
| 3_3 | 02 + reasoning budget 1500, full input paths, closing reminder with load reminder | not kept (changed in place) | 2 passes, 233 checks |
| 3_4 | 3_3 + BM25 picks of skill and helpers, delivered after call 1 + rewritten process skills | not kept | 3 passes, 166 checks (delivered in the first message instead: 2 passes, 158; replies twice as long) |
| 3_5 | 3_4 + edit-not-rewrite tools (refused overwrite, edit_file with syntax check and edited region) | not kept | 4 passes, 149 checks; the tools were never used (the model works in the session, not in files) |
| 3_6 | 3_5 + continuation of replies cut at the token limit + harness output checks (missing named files, unreadable files, NaN, empty values) and one hold before finishing | `03_6_notebook_checks_continuation/` | 3 passes, 257 checks (best total); repeat on four units: near-misses flip |
| 3_7 | native tool calling: write/append/edit with `run`, read_file, no session | `03_7_tool_calling/` | two units: momentum PASS, fama-french PASS 101/101 (after the edit_file fix) |
| 3_8 | 3_7 + 3_6's output checks, salvage of cut write calls + a `python` notebook tool | not kept | 5 passes / 235 checks, then 3 / 139; cut tool calls come back empty from the route (salvage never fires) |
| 3_9 | 3_8 + size cap enforced in write/append (6,000 characters), lost-call note, no scripts in the output folder, not-run note, hard watchdog | not kept | fama-french PASS with no lost replies (2 size refusals, then smaller parts); FX carry 0/45 |
| 3_10 | 3_9 + named-file count at two moments (after a run that saved nothing; when 6 or fewer requests remain) + "save each output in its section" in the tool descriptions | not kept | FX carry 7/45 (first saved deliverable) |
| 3_11 | 3_10 + tolerant arguments: aliases (code/contents/text to content, file_path to path, old_str/new_str), unknown fields dropped and named, meaning-changing fields refused, bad-argument log | submitted as **04** (`04_tool_calling_hybrid/`) | 5 passes in each of two 8-unit runs |

## Lessons so far

- The rhythm decides most results: replies cut at the 4,000-token limit and whole-script rewrites cost requests.
- Knowledge (skills, helpers) helps when it arrives after the first step; in the first message it doubled reply length.
- In the notebook harness the model works in the session; with native tools it writes files in sections and edits
  them, as in the harnesses it was trained with.
- Single runs vary by several checks; compare totals and repeated runs, not one pass count.
