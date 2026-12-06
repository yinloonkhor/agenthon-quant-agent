---
name: spec-compliance
description: Requirements checklist, method choice, and a check against the saved files
keywords: *
---
# Spec compliance (always applies)

Most failures are not doing what the task text says, not hard maths.
1. Before coding, list the requirements in your first reply, one line each, quoting the task text (see
   playbook/requirements-audit.md), then start coding in the same reply.
2. Method choice (the one rule for this question):
   - If the task requires a specific method or scheme, or asks for outputs that only that scheme produces
     (grids, exercise boundaries, convergence tables, parameters of a named estimator), implement and debug that
     method. A closed form is then only a check.
   - If the task says any method or any equivalent method is acceptable and lists only properties of the final
     outputs, use the most reliable method that meets every stated requirement. An exact closed form is acceptable.
   - Either way, validate with an independent check, and say which case applies in that list.
3. Use exactly the inputs, columns, statistics and protocol the text names. Compute every reported number and
   flag from your results.
4. Before finishing, reload the saved files and tick every line of the list with printed evidence.
