---
name: spec-compliance
description: Requirements checklist, method choice, and a check against the saved files
always: true
---
### Requirements
Most failures come from not doing what the task text says, not from hard maths. The # comment requirements of call 1
cover:
- every named method, formula and worked example (a worked example settles an ambiguity: reproduce it);
- conventions: compounding, day count, units, signs, rounding, ordering, time zero;
- file names, formats, column and key names, column order, data types (true/false versus 1.0);
- data cleaning, filtering and edge-case rules, and any random procedure (the named generator calls, in order, with
  the seed).

### Method choice
- If the task requires a specific method or scheme, or asks for outputs only that scheme produces (grids, exercise
  boundaries, convergence tables, parameters of a named estimator), implement and debug that method; a closed form is
  then only a check.
- If the task allows any method and lists only properties of the final outputs, use the most reliable method that
  meets every stated requirement; an exact closed form is acceptable.

### Building the solution
- No stand-ins: never fill outputs with mock, placeholder, scaled or constant values, uniform weights, zeros or
  literal flags. A lookup raises on a missing key instead of defaulting to 1 or 0.
- Random draws: make each draw its own statement, in the order the task lists them (the first-listed component
  first), with the size the task states. Never draw inside np.where or another expression: its argument order can
  reverse the draws and change every sample.
- Outputs the task says must agree (sensitivities that match differences of the price, parts that sum to a total)
  come from one computation; assert that they agree.
- Build in dependency order (inputs, model or curve, pricing, sensitivities, optimization, summary) and sanity-check
  each block before building on it.
- If you cannot implement something, print a note saying so; never fill its slot with another method's numbers.
