# Build a numerical scheme from first principles
Use this when the task names a numerical method (finite-difference PDE, lattice, Monte Carlo, root finder,
quadrature) or you cannot recall its published form.
1. State the continuous problem: the equation, its domain, the initial or terminal condition, the boundary
   conditions, and the quantity you must output.
2. Discretise one interior point by hand: write the update for node i in terms of its neighbours, with every
   coefficient named. Put that formula in one function, then write the rest of the code.
3. Test the pieces on cases with a known answer before the full run. Apply the operator to a constant, a linear
   function and the payoff or initial condition, and compare with what the equation predicts. Check one step on a
   tiny grid by hand. Compare a limit case with a closed form.
4. Check scale before scale-up: time one case on a coarse grid, then refine and watch the error shrink at the
   expected rate. An error that does not shrink is a bug in the operator or a boundary, not a reason to change method.
5. If it fails, bisect. Decide which piece is wrong (operator, boundary, time stepping, output extraction) by
   replacing one piece at a time with a trivially correct version, for example a dense solve of the interior.
6. Quantities derived from the solution (sensitivities, exercise boundaries, error estimates) are read from the same
   numerical solution, and a second formula serves only as the check.
