---
name: spec-compliance
description: Requirements checklist, method choice, and a check against the saved files
always: true
---
# Spec compliance (always applies)

Most failures are not doing what the task text says, not hard maths.
1. At the top of solve.py, write the requirements as one short block of # comments (at most about 10 lines; reason in your thinking, not in code comments), one line each: the output or field, the quoted
   task phrase, and how you will check it (see "Requirements audit" below).
2. Method choice (the one rule for this question):
   - If the task requires a specific method or scheme, or asks for outputs that only that scheme produces
     (grids, exercise boundaries, convergence tables, parameters of a named estimator), implement and debug that
     method. A closed form is then only a check.
   - If the task says any method or any equivalent method is acceptable and lists only properties of the final
     outputs, use the most reliable method that meets every stated requirement. An exact closed form is acceptable.
   - Either way, validate with an independent check, and say which case applies in that list.
3. Use exactly the inputs, columns, statistics and protocol the text names, including every clamp, floor or cap
   it prescribes (list them). Compute every reported number and flag from your results; a self-check flag you
   write must hold for your own numbers: if it is False, fix the code or the check and rerun before finishing.
   If a JSON key name and the task's sentence disagree on what is counted or measured, the key name decides
   (n_prices counts prices); an explicit sentence beats a conflicting parameter. A stated rule is the whole rule:
   a stopping test on max|mu_new - mu_old| tests only mu (no extra sigma or likelihood condition), and a
   qualifier such as "(uncentered)" applies only to the metric it is attached to.
   A per-level quantity uses level i's own column of every component: `flow_i = df[f'{side}_limit_{i}'] -
   df[f'{side}_cancel_{i}'] - df[f'{side}_market_{i}']`, never an aggregate column (total buys/sells) at every level.
   A unit conversion the task names (a base temperature F to C) converts that quantity only: other parameters
   (a strike, a tick value) are used exactly as given. A rule written with placeholders ("if x >= 0, A leads B")
   fills a label field with the entity's actual id (the pair's first id), never the letter A.
   An entity or pair field (max_..._manager, max_..._pair) holds the bare input label(s): `label` or `[label_i, label_j]`, never 'label (CIK n)'.
   When the inner keys of an output object are not given, key it by the bare category labels the task
   defines (`late`, `missing`), not by copies of other output keys (`n_late_rows`, `n_missing_rows`).
   When the inner keys are given, emit every key the template lists, including a line the text treats apart (a
   cash or 'other' entry with a one-sided rule); "..." repeats the same key set. Print missing keys after saving:
   reload the file and print set(template keys copied from the task) - set(saved keys); one misspelt key fails all its tests.
   Nesting order is the task's path: an example out["a"]["delta"]["fd"] means out[item][greek][method], even if your loops
   run method first; after saving, print one full path copied from the task.
   The key-name rule settles what is counted; a formula the task writes for that key itself ("key: sum of the
   amounts as given") is applied literally even if the name hints at a conversion (per share, annualised).
   A convention listed only under Conventions/Notes (the ddof of a cross-sectional standardization, a zero-std
   rule) still names a pipeline step: do that step (z-score the regressors each period) even if no step says so.
4. Many output files: one function per file, each called in its own try/except so one crash cannot stop the
   later files; write the cheap or closed-form files first (the first run of solve.py saves every closed-form output and
   plot before any Monte Carlo or rolling loop). Save each result as soon as it is computed (helpers.data.update_json for JSON outputs), so a late error
   never leaves a file missing. At the end of solve.py, after every output file is saved, reload the saved files and print one short PASS/FAIL
   line per requirement, including rows saved vs input entities for per-entity files (an append inside one if-branch
   keeps one type only). Assert only after the saves: a failing assert before them loses every output (before the saves, a skill's
   "assert it" means print FAIL; input parsing checks such as no NaT may stop early).
5. Fixing a given buggy script: take the task's rules one by one and find the line implementing each (day count
   per leg, curve per leg, step order, sign); a function the script defines but never calls usually marks a bug.
   Change only lines that break a rule; keep inputs it already reads correctly (a maturity from the quote file).
   Never retype a given script; patch it: `src = open(path).read()`, then per broken rule `assert src.count(old) == 1, old;
   src = src.replace(old, new)`, then `exec(compile(src, 'fixed.py', 'exec'), {'__name__': '__main__'})`. Zero residuals
   prove nothing when the check reuses the buggy function: go through every rule, not until it reprices.
6. A flag "A increases (decreases) with B" is tested along B ascending exactly as named: sort by B, check the
   sign of diff(A) (strict only when the task says strictly); not along distance from spot or intuition.
   Such a flag stating a property the model must have (a hit probability falls as H rises and grows with T; a price
   rises with S when S0 alone is bumped, K fixed, never K = m x S) that comes out False is a bug in the formula or the
   check (direction, df.T): fix it before saving.
7. An intermediate the task names only in prose ("reported as the X intermediate", "also report X") goes into
   solution.json under that exact key even when the JSON template omits it.
8. A rounding rule the task states for a file ("JSON numeric outputs rounded to 6 decimals") covers every number in
   it (float(x) is not rounding: every JSON write is json.dump(r6(out), f)), medians, means and other aggregates included (round after aggregating): round in the one writer and reload
   the file to check that no float carries more decimals than stated. JSON writer: `def r6(o): return {k: r6(v) for k, v in o.items()} if isinstance(o, dict) else [r6(v) for v in o] if isinstance(o, list) else round(float(o), 6) if isinstance(o, (float, np.floating)) else o`, then json.dump(r6(results), f).
   It rounds value columns only: key or label columns (a 0.999 confidence level, ids) keep exact values, so round
   per column, never float_format the whole frame.
9. Run scripts with run_file (or by writing them): a subprocess.run you start yourself lacks the helpers path
   (ModuleNotFoundError: helpers), which is never a reason to retype a helper's formula from memory.
10. Keep solve.py compact (about 150-250 lines): no docstrings or banner prints, no branches for empty inputs the data
   does not have, one function reused per period or sample (not copies). Longer replies are cut into syntax-error spirals.
11. Fields the task says are empty strings stay None/NaN until the writer, which maps missing to '' (never fillna(0) or
   0.000000). f'{np.nan:.6f}' is 'nan', so a fixed-decimal column is `df[c] = df[c].map(lambda x: '' if pd.isna(x) else f'{x:.6f}')`;
   an int id/time column with blanks: `df[c] = df[c].map(lambda x: '' if pd.isna(x) or x == '' else str(int(x)))` (never to_numeric(...).fillna(0).astype(int)). A JSON template whose top level is an object ({"trades": [...]}) is saved as that object, not a bare list.
   'For each X key (`k1`, `k2`): fields ...' is one object keyed by those names: json.dump({k: rec for k, rec in ...}),
   never a list of records carrying a name field (tests index saved[k][field]).
12. CSV headers: a date or label index is written as the task's named first column (df.rename_axis('date').to_csv or
   reset_index()); reload and compare the header with the task's list exactly ('Unnamed: 0' fails).
   Rows 'sorted by A then B': one stable sort_values([A, B]) on the final stacked frame before writing (per-group blocks are not).
