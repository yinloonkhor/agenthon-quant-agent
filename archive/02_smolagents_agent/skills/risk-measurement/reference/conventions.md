# Risk measurement notes

- State the sign convention: VaR and ES as positive loss numbers unless the task says otherwise.
- ES at level alpha is at least VaR at the same level. VaR rises with the confidence level.
- Quantile definition matters: use the interpolation or method the task names; otherwise state the
  one used in a print statement. Write the task's formula on the sample it names: np.quantile(losses, 0.99,
  "lower") is not -np.quantile(returns, 0.01, "lower") (discrete methods flip). "The smallest x with
  P(L <= x) >= alpha" and "sorted losses at index ceil(alpha n) - 1" are method="inverted_cdf" on losses.
- ES tail: "beyond VaR" may mean losses > VaR (strict) or >= VaR, or the k worst; on a discrete distribution
  (FFT, migration models) these differ. helpers.risk.historical_var / historical_es / discrete_var_es take the
  sample side and the tail rule as arguments.
- Horizon scaling by sqrt(time) only if the task says so; use returns of the correct frequency.
- VaR backtests, unless the task says otherwise: the forecast for day t uses only data before t (the window ends at
  t - 1) and is compared with the day-t loss; the first test day is the first with a full (or the stated minimum)
  window; an exceedance is loss > VaR, strictly. Print the number of test days and the first test date.
- Check by re-estimating on a sample drawn from the fitted distribution, or by counting
  exceedances against the stated confidence level.
- For fitted models (GARCH, copulas, EVT) check parameter bounds and stationarity conditions.
