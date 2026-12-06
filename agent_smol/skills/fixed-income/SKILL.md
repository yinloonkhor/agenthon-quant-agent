---
name: fixed-income
description: Curves and bonds: bootstrapping, discount factors, zero and forward rates, yields, duration and convexity, key-rate sensitivities, hedging, FX forwards and quote conventions; specialist skills extend it for short-rate models and dated curve building. Use when a task builds a curve, prices or hedges bonds or swaps, or converts rates or currencies.
---
# Fixed income and FX: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Time and rates: day count, compounding (simple, periodic, continuous), payment frequency and schedule.
- Quotes: what each input is (par yield, zero rate, price; clean or dirty) and in which units (percent, decimal,
  basis points).
- Sensitivities: which quantity is bumped (par quote, zero rate, yield), by how much, with which shape.
- FX: a pair XXX/YYY is units of YYY per 1 XXX; the pip size (0.0001, or 0.01 for JPY pairs); which side (bid or
  ask) each leg uses; forward points = (forward - spot) / pip size.

## 2. Build in this order
1. Cash flows (times and amounts) for every instrument.
2. The curve: bootstrap from the shortest instrument, solving each discount factor so that instrument reprices.
3. Analytics from the cash flows (price, yield, duration, convexity, DV01), then bumps or hedges.
4. FX: spot and inverse quotes, crosses, forwards, then positions and P&L per currency.

## 3. Use the tested helpers (pass the conventions above as arguments)
- helpers.fixed_income: year_fraction (intraday=True for timestamps with a time of day), discount_factor,
  zero_rate, bond_cashflows, price_from_yield, yield_from_price, bond_risk, bootstrap_par_curve (par yields on
  the full coupon grid), bootstrap_par_curve_gaps (maturities with gaps, short bills), interp_curve (returns
  (zero_rates, dfs)), add_months, add_business_days, key_rate_bump, nelson_siegel, svensson
- caps, floors and swaptions: helpers.options.black76
- FX: helpers.fx.fx_forward (covered interest parity), fx_delta, fx_strike_from_delta

## 4. FX quoting rules
- Inverse: bid(YYY/XXX) = 1 / ask(XXX/YYY) and ask = 1 / bid.
- Cross from A/B and B/C: bid(A/C) = bid(A/B) * bid(B/C), ask(A/C) = ask(A/B) * ask(B/C).
- Cross from A/B and C/B: bid(A/C) = bid(A/B) / ask(C/B), ask(A/C) = ask(A/B) / bid(C/B).
- Forward: the higher-rate currency trades at a forward discount.
- Exposure: every trade has two legs, base and quote; report every currency touched, the reporting currency
  included.

<!-- noindex -->
Bonds and FX forwards (the task's definition wins):
- Dirty = clean + accrued; solve the yield on the dirty price (all future cash flows).
- Modified duration = Macaulay / (1 + y/k) for k compounding periods a year (= Macaulay for continuous).
- DV01/PV01: sign, bump and size follow the task; common: price change for a 1bp fall in yield
  (-dP/dy * 0.0001), positive for a long bond; variants: per 100 face, per notional, central difference.
- FX forward bid/ask (simple rates, t by each currency's day count): F_bid = S_bid (1 + r_quote_bid t) /
  (1 + r_base_ask t), F_ask = S_ask (1 + r_quote_ask t) / (1 + r_base_bid t) (worst side for the client).
  One deposit rate per currency and tenor (no bid/ask rates; decide this at once, never spend thinking on it):
  `g = (1 + r_q * t_q) / (1 + r_b * t_b); F_bid, F_ask, F_mid = S_bid * g, S_ask * g, S_mid * g`.
  cip_deviation_bps with no market forward quote = (F_mid / (S_mid * g) - 1) * 1e4 (~0 when F is built by CIP),
  never the forward premium (F - S) / S.
- FX dates (the task's calendar wins): spot = trade date + 2 business days (T+1 for USD/CAD, USD/TRY,
  USD/RUB, USD/PHP) on the union of both currencies' holidays (add_business_days(d, 2, holidays=union));
  for USD pairs spot cannot be a USD holiday. Forward date = add_months(spot, m, "modified_following",
  holidays=union); if spot is the month's last business day, pass that month's last calendar day instead
  of spot, with eom=True (eom only acts on a calendar month-end); year fractions per each currency's day count.
- FX smile from broker quotes (approximation; the task's definition wins): sigma_25C = ATM + BF + RR/2,
  sigma_25P = ATM + BF - RR/2 (RR = call - put, BF = average - ATM).
- Premium-included delta (premium paid in the base currency) = spot delta - V/S, V the premium in quote
  units per 1 base; equals fx_delta(..., "spot_premium_adjusted") = w e^{-r_for T} (K/F) N(w d2).
- FX forward MTM when unstated: side * N_base * (F_now - K) in quote currency, times DF_quote(delivery) if
  the task discounts. P&L attribution: spot = revalue with only spot moved, carry = with only time moved,
  residual = total - spot - carry; assert the parts sum to the total.
- FRN between resets (projection = discount curve, no spread): dirty = (100 + next known coupon) *
  DF(next reset date); clean = dirty - accrued.
- Callable bond with no model given: price = min(PV to maturity, PV to each call date with the call price)
  at the given yield/curve (yield-to-worst view).
- T-bills: money-market yield DF = 1/(1 + y T), or discount basis P = 1 - d T (US: ACT/360); state which.
<!-- /noindex -->

## 5. Check before saving
- Every input instrument reprices from the final curve; par instruments price at par.
- Macaulay duration is at most the maturity (equal for a zero-coupon bond); DV01 and convexity have plausible
  sizes.
- FX: bid < ask everywhere; forward - spot has the sign and size of about spot * (r_quote - r_base) * T;
  a trade's two legs in the reporting currency net to its value.

## 6. Common traps
- Placeholders such as yield = coupon, or a closed-form par-to-zero shortcut where a bootstrap is asked.
- Renormalizing hedge weights after solving.
- A trade quoted in the reporting currency passing a check that hides a quote-direction error elsewhere.

<!-- noindex -->
## Notes from my own past mistakes
- CIP for BASE/QUOTE: forward = spot x quote growth / base growth (helpers.fx.fx_forward with r_dom = quote rate, r_for = base rate); the higher-rate currency trades at a forward discount. Each currency uses its own day count.
- Every PnL component (spot, carry, residual) carries the trade's direction sign, applied before converting to the reporting currency. The quote leg of an FX forward is -sign x notional_base x forward.
- Discounted dated cash flows give the dirty price; clean = dirty - accrued. Times to cash flows use the discounting day count even when accrued uses another; an FRN's known next coupon is discounted to the next reset date.
- When the task interpolates g(T) rather than zero rates, use bootstrap_par_curve_gaps(..., interp="log_linear_df").
- Implied yields from forwards and CIP bid/offer (NDF too): invert CIP for the non-USD leg and take every side from the task's side mapping, never mids.
- FX swap roll: the far leg's direction fixes the side for both legs; swap points = far - near on that side; pips = points x the pair's point multiplier.
- A forward rate in a row keyed by maturity T is the rate for the period ending at T: f(T_prev, T) = ln(DF(T_prev)/DF(T)) / (T - T_prev) (continuous), the first row equal to its spot rate; not the period starting at T.
- Cross A/C through USD = A/USD x USD/C: a leg already quoted that way is used as is; a leg quoted the other way (USD/A, C/USD) is inverted with bid = 1/ask, ask = 1/bid. Check each cross mid against mid(A/USD) x mid(USD/C) from mids; a cross off by orders of magnitude has a leg inverted.
<!-- /noindex -->
