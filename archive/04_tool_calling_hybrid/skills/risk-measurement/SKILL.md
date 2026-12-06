---
name: risk-measurement
description: Risk measures and fitted models: VaR and ES, tail and extreme-value fits, maximum likelihood, GARCH-type and realized volatility, mean-reverting and jump processes, copulas, VaR backtests, credit migration and default models. Use when a task estimates VaR, ES or volatility, fits a loss, return or price-process model, backtests VaR, or models credit risk.
---
# Risk measurement: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Sign: losses (positive = loss) or returns. VaR and ES are reported as positive losses unless the task says
  otherwise.
- Tail rule: how the VaR quantile is read ("the smallest x with P(L <= x) >= alpha" is
  np.quantile(losses, alpha, method="inverted_cdf"); losses and returns flip under discrete methods), and whether
  ES averages the losses beyond the VaR (strictly) or at and beyond it.
- Window: the estimation window, whether the current day is inside it, and the first date that gets a value. In a
  VaR backtest the forecast for day t uses data up to t - 1 and an exceedance is loss > VaR.
- Model settings: the distribution and its parameters (a "standard" Student-t has scale 1), the EWMA lambda, the
  start value of any recursion (first squared return, sample variance, or a stated number) and whether today's
  variance already includes today's return, and the horizon rule (sqrt(10) only if the task says so).
- Simulation: generator, seed, draw order and number of draws exactly as stated.

## 2. Build in this order
1. Returns or losses from the inputs as stated (simple or log; positions or weights).
2. One function per named method, each returning VaR and ES for one confidence level.
3. Horizon scaling, then the tables and summary the task names.

## 3. Use the tested helpers (pass the conventions above as arguments)
- historical VaR / ES: helpers.risk.historical_var, historical_es
- normal and Student-t: helpers.risk.normal_var_es, student_t_var_es
- EWMA variance: helpers.risk.ewma_variance (lam, init, timing)
- GPD tail: helpers.risk.gpd_var_es; a discrete loss distribution: discrete_var_es
- backtests: helpers.risk.kupiec_pof, christoffersen; GARCH(1,1): helpers.garch; copulas: helpers.copula
If the task gives its own formula, use the formula and print the helper's number next to yours.

## 4. Check before saving
- ES >= VaR, and VaR grows with the confidence level.
- Exceedances of a VaR are close to (1 - alpha) x n.
- Every fitted parameter converged and differs from its start value; a Student-t scale is not the standard
  deviation (std = scale x sqrt(df / (df - 2))).
- Magnitudes: a 1-day 99% VaR of a single stock is usually a few percent of its value.

## 5. Common traps
- Two methods that return the same number: one of them is a stand-in.
- A GPD fitted to excesses has location 0 (genpareto.fit(excess, floc=0)).
- GARCH on returns multiplied by 100 gives omega in percent squared: convert back.
