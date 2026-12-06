# Curve and bond workflow
1. Bootstrap in order from the shortest instrument, solving each new discount factor so that instrument
   reprices to its quote. A closed-form par-to-zero conversion is not a bootstrap unless the task says so.
2. Reprice every input instrument from the final curve. Residuals must be near zero.
3. Compute every analytic from the cash flows: yield by solving price(y) = price, Macaulay duration from
   discounted cash flows, modified duration from yield and compounding, DV01 from price and duration,
   convexity from the cash flows (analytically, under the stated compounding or the discount factors the task
   names); use second differences only for an effective convexity. Never use placeholders such as yield = coupon.
4. Key-rate sensitivities: bump exactly the quantity the task names, by its size and sign: par quotes
   (re-bootstrap, then reprice) or spot/zero rates at a key tenor (with the stated shape of the bump, for example
   triangular between neighbouring key tenors), then difference as stated. If the task names none, bump the par
   quotes and re-bootstrap.
5. Callable, floating and other special instruments: implement the cash-flow or cap logic the task describes.
   Check that the callable value does not exceed the plain value, and that a floater reprices near par at resets.
6. Hedging and optimization: the objective must contain every term the task lists (all scenarios and
   factors). Do not renormalize weights after solving unless told. Use consistent inputs for each date.
7. Factor models (PCA): project loadings onto instruments, and compute explained variance from eigenvalues.
8. FX and cross rates: when the text gives a worked example for a quotation convention, reproduce it
   numerically for each branch (direct, inverse, cross), and check that magnitudes look like real market levels.
   Write one explicit currency converter that handles both quote conventions (a XXX/USD quote multiplies,
   a USD/XXX quote divides) and raises on a missing pair. Check every currency's value against a known
   magnitude. Passing checks on trades quoted in the reporting currency can hide convention errors.
   Exposure per currency: every FX trade has two legs, the base currency (+notional when bought, -notional when
   sold) and the quote currency (the opposite sign, notional x trade rate). Report every currency the legs touch,
   the reporting currency (USD) included: never set it to zero or drop it because it is the reporting currency.
   Check: for each trade, the USD values of its two legs net to roughly its mark-to-market, not to one leg.
9. Sanity targets for each building block before using it: par instruments reprice to par, a bond's
   duration is at most its maturity (equal for a zero-coupon bond), convexity is of order a few for short
   bonds and rises to hundreds for long ones, and effective duration and key-rate sums agree. An absurd
   magnitude means a bump size or scale error.
