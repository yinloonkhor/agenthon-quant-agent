# Archive

Every version of the agent I built for Agenthon 2026 Track 1 (a NeurIPS 2026 competition), from the first hand-written loop to the Final
submission. Each folder is a snapshot of the code as it was built into that version's image, left as it ran.
The notes on each version (design, test runs, what I learned) are in [`notes/`](notes/).

Scores are from the competition leaderboard. Versions 02 to 08 were scored on the Development set; 09 was scored
on the hidden Final set, which is harder, so its number is not comparable with the others.

## Changelog

| Version | Main idea | Score | Code | Notes |
|---|---|---|---|---|
| 01 | Hand-written tool loop modelled on OpenCode (read, write, edit, bash) | not submitted | [01](01_opencode_style_agent/) | [notes](notes/01_opencode_style_agent.md) |
| 02 | Switch to a smolagents `CodeAgent`: write and run code in one step | 0.2791 | [02](02_smolagents_agent/) | [notes](notes/02_smolagents_agent.md) |
| 03 | Harness-driven phases (understand, build, verify, finish) and a finish gate | 0.2326 | [03](03_smolagents_phases_agent/) | [notes](notes/03_smolagents_phases_agent.md) |
| ↳ 3_1 | Build in sections, warning labels, compact-code rule | not submitted | [3_1](03_1_sections_warnings/) | [notes](notes/03_1_sections_warnings.md) |
| ↳ 3_2 | Closing reminder and a short-code example | not submitted | [3_2](03_2_reminder_example/) | [variants](notes/03_variants.md) |
| ↳ 3_6 | Continuation of cut replies and output checks before finishing | not submitted | [3_6](03_6_notebook_checks_continuation/) | [variants](notes/03_variants.md) |
| ↳ 3_7 | Native tool calls instead of code in text | not submitted | [3_7](03_7_tool_calling/) | [variants](notes/03_variants.md) |
| 04 | Own loop on native tool calls, with the rules enforced by the tools rather than the prompt | failed on the platform | [04](04_tool_calling_hybrid/) | [notes](notes/04_tool_calling_hybrid.md) |
| 05 | Skill families with BM25 retrieval, the model's trained tool names, its reasoning sent back each turn | 0.3605 | [05](05_skill_families/) | [notes](notes/05_skill_families.md), [variants](notes/04_variants.md) |
| 06 | Spec audit of saved files and lints of the agent's own scripts | **0.3721** | [06](06_spec_audit/) | [notes](notes/06_09_versions.md) |
| 07 | More output checks and a second hold before finishing | not recorded | [07](07_checks_holds/) | [notes](notes/06_09_versions.md) |
| 08 | Richer input previews and the Final's limits (25 requests, 1,200 s) | not recorded | [08](08_final_limits/) | [notes](notes/06_09_versions.md) |
| 09 | Recovery from cut replies, a repeated-error breaker, notes from pass-vs-fail analysis | **Final 0.1429, rank 7 of 61** | [09](09_final_7_25/) | [notes](notes/06_09_versions.md), [variants](notes/07_09_variants.md) |

Rows marked ↳ are experiments on top of 03 that were kept as code. Most other experiments were changed in place,
so they exist only as rows in the variant notes.

## What changed the score most

- **Native tool calls (04).** The model was trained on agent harnesses with tool calls, so it worked better
  writing files in sections and editing them than writing code inside its replies.
- **Enforcing rules in the tools (04 onwards).** The model ignored most prompt rules but followed tool refusals and
  the list of tools it was given.
- **Sending its reasoning back (05).** My loop had been dropping the model's reasoning every turn; keeping it cut
  run time by about a third.
- **Retrieval coverage (05).** The right skill loaded for 85 of 86 practice units, up from 41.
- **Learning from failures (09).** Six rounds of comparing passing and failing runs, with the fixes written as
  exact code lines because the model skipped prose.

## Running an old version

Each folder builds on its own, for example:

```bash
docker build -t t1-agent:v05 archive/05_skill_families
```
