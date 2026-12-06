# Requirements audit

## Requirements list (the # comment block at the top of solve.py)
One short line per requirement: the quantity, file or field; the phrase of the task that defines it; how you will
check it. Cover:
- every named method, formula and worked example (a worked example settles ambiguity: reproduce it);
- conventions: compounding, day count, units, signs, rounding, ordering, time zero;
- input and output file names, formats, column and key names, column order, data types (true/false vs 1.0);
- data cleaning, filtering and edge-case rules, and any random procedure (the named primitives, in order, with the seed).

## Twelve rules for any task
1. Do not add transformations or filters the text does not ask for. Apply each filter or sample rule per
   specification, using only that specification's own variables.
2. Implement the method as chosen under the method-choice rule. If a step is hard, do the hard step: a shortcut
   that returns plausible numbers silently becomes a wrong answer.
3. No stand-ins. Never fill outputs with mock, placeholder, scaled or constant values, uniform weights, zeros
   or literal flags. Every reported number and summary flag is computed from your results and tests the
   condition it names. A lookup or conversion helper raises on a missing key instead of defaulting to 1 or 0.
4. Outputs that the task says must agree (sensitivities that match differences of the price, parts that sum
   to a total, values that satisfy a stated identity) come from ONE computation. Use a closed form only as the
   check. A quantity reported in several files is defined once. Assert that they agree.
5. Build in dependency order and finish a block before building on it: inputs, model or curve, pricing,
   sensitivities, optimization, stress, summary. Sanity-check each block (known-answer case, bounds, magnitudes).
6. If a method is named but its formula is not given, recall the published form and validate it: it must reduce to
   simpler known cases and its error against an accurate benchmark must be small where the method is valid. A
   large error means a wrong formula.
7. If a helper would have caught an error (an exact pricer, a reference formula) and you do not call it, call it.
   Two different methods returning bit-for-bit identical numbers means one is a stand-in (agreement to many
   digits is what a correct numerical method and a closed form should show).
8. If you cannot implement something, print a note saying so. Never fill the slot with another method's numbers.
9. If the method misbehaves, spend your remaining requests debugging it against a known-answer case.
10. Output you see is cut to 1,500 characters: keep the PASS/FAIL lines brief. Check key names, column order and
    value types exactly as written.
11. A metric named but not defined: use the common reading (1-based rank over the full set, decimal ratios,
    |new - old| for a shift) and print the choice in the run output. A count key n_<thing> counts that thing
    (n_prices = price rows); "average ratio" = mean of per-item ratios unless stated.
12. A cleaning cascade: apply the filters in the stated order, count each row under the first filter it fails,
    and assert raw = kept + sum of removed counts.
