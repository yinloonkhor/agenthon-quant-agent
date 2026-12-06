# Fixed income notes

- Relations for continuously compounded rates: df(T) = exp(-z T); forward from T1 to T2 =
  (z2 T2 - z1 T1) / (T2 - T1). Convert compounding conventions explicitly.
- Bootstrapping: when coupon dates fall between known maturities, those discount factors depend on
  the unknown point. Solve for the unknown zero rate with a root finder so the par bond reprices
  to 1.0, interpolating intermediate zero rates the way the task says.
- Verify a bootstrapped curve by repricing every input instrument with the final curve.
- Short-rate models (CIR, Vasicek): check parameter positivity and any stated stability condition;
  bond price from the closed form, then compare model yields with market yields in magnitude.
- Duration and convexity: check signs, and compare with a finite-difference bump of yield.
- Keep day-count and payment frequency exactly as given.
