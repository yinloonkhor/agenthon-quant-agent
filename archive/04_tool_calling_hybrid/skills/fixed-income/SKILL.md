---
name: fixed-income
description: Curves and bonds: bootstrapping, discount factors, zero and forward rates, yields, duration and convexity, key-rate sensitivities, hedging, short-rate models, FX forwards and quote conventions. Use when a task builds a curve, prices or hedges bonds or swaps, or converts rates or currencies.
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
- helpers.fixed_income: year_fraction, discount_factor, zero_rate, bond_cashflows, price_from_yield,
  yield_from_price, bond_risk, bootstrap_par_curve, key_rate_bump, nelson_siegel, svensson
- caps, floors and swaptions: helpers.options.black76
- FX: helpers.fx.fx_forward (covered interest parity), fx_delta, fx_strike_from_delta

## 4. FX quoting rules
- Inverse: bid(YYY/XXX) = 1 / ask(XXX/YYY) and ask = 1 / bid.
- Cross through a common currency: multiply or divide the two quotes, taking for each the side that keeps
  bid < ask (a bid of the cross uses the side at which you can actually trade both legs).
- Forward: the higher-rate currency trades at a forward discount.
- Exposure: every trade has two legs, base and quote; report every currency touched, the reporting currency
  included.

## 5. Check before saving
- Every input instrument reprices from the final curve; par instruments price at par.
- Duration is at most the maturity (equal for a zero-coupon bond); DV01 and convexity have plausible sizes.
- FX: bid < ask everywhere; forward points have the sign the rate difference implies and look like market sizes
  (tens to hundreds of pips for months); a trade's two legs in the reporting currency net to its value.

## 6. Common traps
- Placeholders such as yield = coupon, or a closed-form par-to-zero shortcut where a bootstrap is asked.
- Renormalizing hedge weights after solving.
- A trade quoted in the reporting currency passing a check that hides a quote-direction error elsewhere.
