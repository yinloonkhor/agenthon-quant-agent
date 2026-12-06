---
name: curve-construction
description: Dated curve building: deposits, FRAs, futures, OIS, IRS, basis and FX swaps, schedules, single- and dual-curve bootstraps, interpolation, par and forward rates, cross-currency, bumps. Use when a task builds a discount or projection curve from dated market instruments or reprices swaps on it.
---
# Curve construction: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Dates: trade date, spot lag (often T+2), calendar, roll (usually modified following), end-of-month rule,
  stub (front or back); generate schedules backward from maturity unless told otherwise.
- Per leg: day count (fixed often 30/360 or ACT/365F, floating often ACT/360; OIS by market: USD SOFR
  ACT/360, GBP SONIA ACT/365F, EUR ESTR ACT/360; the task's definition wins), frequency, which curve
  discounts and which projects.
- Quotes: units (percent, bp, futures price 100 - rate), basis spread on which leg, FX pair direction.
- Interpolation (log-linear DF or linear zero), extrapolation (flat zero), time-axis day count.

## 2. Build in this order
1. Dates: helpers.fixed_income add_business_days (spot), add_months(d, m, roll, eom=...) (eom acts only on a calendar month-end date), and
   year_fraction(a, b, convention) per period.
2. Sort instruments by end date; one node per end date.
3. For each instrument in turn: brentq on the new node DF (bracket about 1e-4..2) so its PV = 0, with
   earlier nodes fixed and dates between interpolated (interp_curve(nodes, dfs, t, "df", "log_linear_df",
   "continuous") returns (zero_rates, dfs): take [1] for discount factors); the trial node
   must be inside the interpolation during the solve.
4. Dual curve: bootstrap OIS (discount) first, then the projection curve from FRAs/IRS discounted on OIS;
   basis swaps add a further curve the same way.
5. Analytics last: par rates, forwards, bumps, roll-down.

## 3. Key formulas
- Deposit: P(end) (1 + r tau) = P(start). FRA: F = (P(t1)/P(t2) - 1) / tau.
- Futures: rate = 100 - price; FRA = futures rate - convexity, e.g. 0.5 sigma^2 t1 t2 (Ho-Lee) if given.
- Fixed annuity A = sum tau_i P_d(t_i) with the fixed-leg day count.
- Single curve: par = (P(t0) - P(T_n)) / A, t0 the swap start (float leg telescopes, any float day count).
- Dual curve: par = sum P_d(t_j) tau_j F_j / A with F_j from the projection curve, so
  tau_j F_j = P_f(t_{j-1}) / P_f(t_j) - 1. Using (P_d(t0) - P_d(T)) / A here is wrong.
- OIS: daily compounded leg = P(start)/P(end) - 1 per period, so
  par OIS = (P(t0) - P(T)) / A on its own curve.
- Flat continuous r, k payments a year: par = k (e^(r/k) - 1); a flat rate compounded k times a year gives itself.
- Forward cont. = ln(P1/P2) / (t2 - t1). CIP: F = S P_for(T) / P_dom(T) (pair FOR/DOM);
  helpers.fx.fx_forward, fx_implied_rate for the reverse.
- Cross-currency: basis spread added to the stated leg; MTM resets re-size that leg's notional to the
  other notional times the period-start FX fixing, exchanging the difference.

<!-- noindex -->
Short instruments (the task's definition wins):
- OIS with no fixed-leg frequency given (quotes by start/end only): one payment at maturity, DF(end) =
  DF(start) / (1 + r tau), and print the annual-coupon reading next to it; annual payments when the task
  states a frequency or calls them swaps with coupons.
- Deposits accrue from their own start (usually spot): DF(end) = DF(spot) / (1 + r tau); DF(today -> spot)
  = 1 / ((1 + r_ON tau_ON)(1 + r_TN tau_TN)) from overnight/tom-next quotes when given, else state the
  assumption (e.g. DF(spot) = 1).
<!-- /noindex -->

## 4. Checks before saving
- Every input instrument reprices to about 1e-10 from the final curve.
- DFs decreasing (unless rates are negative); no forward spikes at nodes.
- DF = 1 at the curve's anchor date (valuation date unless the task says spot); dates are business
  days; stubs match the stated rule.
- Parallel bump: shift all quotes (or zeros, as stated) and rebootstrap; key-rate: bump one quote at a
  time; use the task's sign and bp size. Roll-down: same curve, valuation date moved.

## 5. Common traps
- Months as day counts (30, 91) instead of add_months; ignoring end-of-month or roll.
- One day count for every leg.
- Discounting dual-curve swaps on the projection curve, or (P(t0) - P(T))/A for an IRS on OIS.
- Solving against a curve without the trial node (stale interpolation).
- Futures used as FRAs without the stated convexity adjustment; percent vs decimal.

<!-- noindex -->
## Notes from my own past mistakes
- Apply every quote adjustment the task names (e.g. FRA adjustments) to the normalized quotes before deriving forward rates; omitting it breaks the projection curve.
- Par basis: report the total all-in spread (contract spread plus the solved increment) when the task asks for it, not only the increment; validate by checking that PV becomes zero when the contractual spread is replaced by the par basis.
- Compute risks and stresses using the same pricing logic as the base valuation (bump the quotes, rebuild the curves, revalue).
- Dual curve: bootstrap the discount (OIS) curve first; in the projection-curve bootstrap discount both legs with OIS and use the trial curve only for the forwards.
- Each leg accrues with its own day count (fixed vs float), and a pay-fixed NPV = float PV - fixed PV; when fixing a given template, check every function against these sentences.
- After bootstrapping, reprice every input instrument and assert each residual meets the task's stated tolerance; a nonzero residual is a bug, not a finished answer.
  Zero residuals do not test the day count or the NPV sign (the repricer reuses the bootstrap's annuity): the NPV line must
  branch on the pay/receive field, and the fixed accruals must print 0.5 per semi-annual 30/360 period.
- A forward rate in a row keyed by maturity T is the rate for the period ending at T: f(T_prev, T) = ln(DF(T_prev)/DF(T)) / (T - T_prev) (continuous), the first row equal to its spot rate; not the period starting at T.
- Check: a 30/360 semi-annual fixed accrual is exactly 0.5 per full period (ACT/360 gives ~0.507 and lifts the annuity ~1.4%); print the fixed accruals and confirm every function computing a fixed-leg annuity (bootstrap, repricing, valuation) uses the fixed day count.
<!-- /noindex -->
