---
name: spec-compliance
description: Requirements checklist, method choice, and a check against the saved files
always: true
---
# Spec compliance (always applies)

Most failures are not doing what the task text says, not hard maths.
1. In your first code block, write the requirements as # comments, one line each: the output or field, the quoted
   task phrase, and how you will check it (see "Requirements audit" below). Turn each into an assert in solve.py.
2. Method choice (the one rule for this question):
   - If the task requires a specific method or scheme, or asks for outputs that only that scheme produces
     (grids, exercise boundaries, convergence tables, parameters of a named estimator), implement and debug that
     method. A closed form is then only a check.
   - If the task says any method or any equivalent method is acceptable and lists only properties of the final
     outputs, use the most reliable method that meets every stated requirement. An exact closed form is acceptable.
   - Either way, validate with an independent check, and say which case applies in that list.
3. Use exactly the inputs, columns, statistics and protocol the text names. Compute every reported number and
   flag from your results.
4. Before finishing, reload the saved files and print one short PASS/FAIL line per requirement.
