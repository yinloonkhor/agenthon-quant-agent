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
   When the inner keys of an output object are not given, key it by the bare category labels the task
   defines (`late`, `missing`), not by copies of other output keys (`n_late_rows`, `n_missing_rows`).
4. Many output files: one function per file, each called in its own try/except so one crash cannot stop the
   later files; write the cheap or closed-form files first. Save each result as soon as it is computed (helpers.data.update_json for JSON outputs), so a late error
   never leaves a file missing. At the end of solve.py, after every output file is saved, reload the saved files and print one short PASS/FAIL
   line per requirement. Assert only after the saves: a failing assert before them loses every output (before the saves, a skill's
   "assert it" means print FAIL; input parsing checks such as no NaT may stop early).
