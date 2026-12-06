# Pricing workflow
1. Identify the method the task names (closed form, PDE, lattice, Monte Carlo, named approximation) and apply the
   method-choice rule of spec-compliance: a required scheme is implemented, never replaced by a look-alike.
2. Implement a plain Black-Scholes benchmark with the stated dividend and rate conventions, and use it to
   test every other pricer in the limiting cases where they must agree.
3. Finite-difference PDE: derive the discrete operator L once, in one function that builds all row
   coefficients: the second-derivative term carries the S^2 factor, and the drift and reaction terms
   carry their full coefficients (r - q) and r. Build both Crank-Nicolson sides from the same L, as
   (I - dt/2 L) and (I + dt/2 L). Test L first: it should annihilate or reproduce simple functions
   (for instance V = S behaves as the drift term says). Solve each step with a tridiagonal solver
   (scipy.linalg.solve_banded) or the named iterative scheme, and enforce the boundary conditions,
   including the far boundary. Check stability by refining the grid. American style: enforce the
   exercise constraint at every step in the way the task specifies (for example the named SOR or
   projection scheme). Discrete dividends or other jumps are a separate step between time levels,
   with the region below the jump handled deliberately.
   Build the operator once as a matrix over ALL nodes, boundary nodes included, and impose Dirichlet or
   other boundary conditions by overwriting those rows and entries. Do not hand-derive separate boundary
   corrections for the right-hand side: two derivations of the same stencil drift apart (different
   scaling, flipped signs). If you must move a known boundary value across the equals sign, it comes
   from the same coefficients as the matrix row, with the opposite sign.
   Explicit time stepping is only stable for a small time step (in log space about dt <= dx^2 / sigma^2, and
   far smaller in price space). Overflow warnings or exploding values mean it is unstable: use Crank-Nicolson or
   implicit stepping with a banded solve instead of shrinking dt until it runs slowly.
   Known-answer test before anything else: run the same solver on the European contract with no
   dividends and compare with the closed form. Comparing your own American and European outputs with
   each other stays self-consistent even when both are wrong.
4. Exercise boundary: if the task defines how to read it (a scan direction, a threshold, a tolerance), apply
   that rule literally at every time level, at and near expiry included. Otherwise search only where the payoff
   is positive and the constraint binds. A boundary stuck at one grid node means the scan is wrong.
5. Monte Carlo: the task's sampling recipe exactly (seed call, draw order, paths, plain or antithetic, its
   standard-error formula); variance reduction only when asked or left free. Compare with an exact value where
   one exists, minding continuous versus discrete monitoring.
6. Named approximations (series, rational or trigonometric forms): recall the published form, then test its
   errors against exact inversion on the task grid. A large error means a wrong formula.
7. Sensitivities: when the task says they must match differences of the price, derive them from the same
   numerical solution (differences of the price surface, or the solver's own grid values), and use the
   closed-form Greeks only as the check. Always compare each reported sensitivity with a finite-difference bump
   of the saved price, and check put-call parity and the no-arbitrage bounds on the saved prices.
8. Speed: first make a correct small-grid version of the named method and test it against a known
   exact case (for example the same solver on the European contract against Black-Scholes). Then scale up
   with vectorization or banded solvers. If time is short, use a coarser grid of the same method. Change method
   only under the method-choice rule.
9. Optional scheme: if the task allows any method and your numerical scheme still misses the stated checks by about
   the halfway point of your requests, switch to an exact method (a closed form) and say so in your reply.
   Bumping a numerical solver (finite differences of finite differences) is noisy and can break strict sign
   checks: read sensitivities from the solver's own grid on a fine mesh, or use the closed form when allowed.
10. Required scheme: if it gives wrong numbers (prices below intrinsic, American below European, negative vega),
   debug that scheme against the known case. Do not replace it, and do not write mock, scaled or constant values
   to fill the outputs.
