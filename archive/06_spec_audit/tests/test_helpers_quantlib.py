"""Cross-checks of agent_smol/helpers/options.py against QuantLib's independent implementations.

QuantLib is a dev-only dependency (not in the agent image). Run in a throwaway container:
  docker run --rm -v <repo>:/repo:ro -w /repo/agent_smol/tests --entrypoint bash t1-smol:dev \
      -c "pip install -q QuantLib && python -m unittest test_helpers_quantlib"
Times are whole days / 365 so QuantLib's Actual/365 Fixed day count gives exactly the same T.
"""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

try:
    import QuantLib as ql
except ImportError:
    ql = None

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

TODAY = None
DC = None


def setup():
    global TODAY, DC
    TODAY = ql.Date(2, 1, 2025)
    ql.Settings.instance().evaluationDate = TODAY
    DC = ql.Actual365Fixed()


def curve(rate):
    return ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rate, DC, ql.Continuous))


def vol(sigma):
    return ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), sigma, DC))


def process(S, r, q, sigma):
    return ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(S)), curve(q), curve(r), vol(sigma))


def date(days):
    return TODAY + int(days)


def kind(option):
    return ql.Option.Call if option == "call" else ql.Option.Put


@unittest.skipIf(ql is None, "QuantLib is a dev-only dependency")
class TestAgainstQuantLib(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from helpers import options

        cls.o = options
        setup()

    def close(self, mine, theirs, rel=1e-6, msg=""):
        self.assertLessEqual(abs(mine - theirs), rel * max(1.0, abs(theirs)), f"{msg}: mine {mine} vs QuantLib {theirs}")

    def test_european_price_and_greeks(self) -> None:
        for S, K, days, r, sig, q in ((100, 95, 365, 0.05, 0.2, 0.02), (50, 60, 91, 0.03, 0.4, 0.0)):
            T = days / 365
            for opt in ("call", "put"):
                inst = ql.VanillaOption(ql.PlainVanillaPayoff(kind(opt), K), ql.EuropeanExercise(date(days)))
                inst.setPricingEngine(ql.AnalyticEuropeanEngine(process(S, r, q, sig)))
                g = self.o.bs_greeks(S, K, T, r, sig, opt, q)
                self.close(float(g["price"]), inst.NPV(), msg="price")
                self.close(float(g["delta"]), inst.delta(), msg="delta")
                self.close(float(g["gamma"]), inst.gamma(), msg="gamma")
                self.close(float(g["vega"]), inst.vega(), msg="vega (QuantLib: per 1.0 of volatility)")
                self.close(float(g["theta"]), inst.theta(), msg="theta (QuantLib: per year)")
                self.close(float(g["rho"]), inst.rho(), msg="rho")

    def test_digitals(self) -> None:
        S, K, days, r, sig, q = 100, 105, 182, 0.04, 0.25, 0.01
        T = days / 365
        for opt in ("call", "put"):
            for payoff, mine in ((ql.CashOrNothingPayoff(kind(opt), K, 7.0), self.o.cash_or_nothing(S, K, T, r, sig, 7.0, opt, q)),
                                 (ql.AssetOrNothingPayoff(kind(opt), K), self.o.asset_or_nothing(S, K, T, r, sig, opt, q))):
                inst = ql.VanillaOption(payoff, ql.EuropeanExercise(date(days)))
                inst.setPricingEngine(ql.AnalyticEuropeanEngine(process(S, r, q, sig)))
                self.close(float(mine), inst.NPV(), msg=f"digital {opt}")

    def test_black76(self) -> None:
        F, K, T, sig, df = 103.0, 100.0, 0.75, 0.22, 0.97
        for opt in ("call", "put"):
            theirs = ql.blackFormula(kind(opt), K, F, sig * math.sqrt(T), df)
            self.close(float(self.o.black76(F, K, T, sig, df, opt)), theirs, msg=f"black76 {opt}")

    def test_barone_adesi_whaley(self) -> None:
        for S, K, days, r, sig, q in ((100, 100, 365, 0.08, 0.25, 0.04), (90, 100, 182, 0.05, 0.3, 0.0), (110, 100, 730, 0.06, 0.2, 0.08)):
            T = days / 365
            for opt in ("call", "put"):
                inst = ql.VanillaOption(ql.PlainVanillaPayoff(kind(opt), K), ql.AmericanExercise(TODAY, date(days)))
                inst.setPricingEngine(ql.BaroneAdesiWhaleyApproximationEngine(process(S, r, q, sig)))
                self.close(self.o.baw_american(S, K, T, r, sig, opt, q), inst.NPV(), rel=1e-5, msg=f"BAW {opt} S={S}")
                if opt == "put" or q > 0:  # QuantLib's boundary: where its BAW value first equals intrinsic. QuantLib
                    # stops its S* iteration at |residual| / K < 1e-6 (ours at 1e-10), so agreement is ~1e-6, not better
                    self.close(self.o.baw_critical_price(K, T, r, sig, opt, q), self.ql_baw_boundary(K, days, r, sig, opt, q),
                               rel=1e-5, msg=f"BAW S* {opt}")

    def ql_baw_boundary(self, K, days, r, sig, opt, q):
        quote = ql.SimpleQuote(K)
        proc = ql.BlackScholesMertonProcess(ql.QuoteHandle(quote), curve(q), curve(r), vol(sig))
        inst = ql.VanillaOption(ql.PlainVanillaPayoff(kind(opt), K), ql.AmericanExercise(TODAY, date(days)))
        inst.setPricingEngine(ql.BaroneAdesiWhaleyApproximationEngine(proc))
        def exercised(S):  # past S* QuantLib returns intrinsic itself; near S* the formula only touches it (smooth pasting)
            quote.setValue(S)
            return inst.NPV() == (S - K if opt == "call" else K - S)
        lo, hi = (K, 5 * K) if opt == "call" else (K / 5, K)  # call: continue below, exercise above; put the reverse
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if exercised(mid) == (opt == "call"):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def test_barriers(self) -> None:
        S, days, r, sig, q, rebate = 100.0, 274, 0.04, 0.3, 0.01, 0.0
        T = days / 365
        types = {"down_in": ql.Barrier.DownIn, "down_out": ql.Barrier.DownOut, "up_in": ql.Barrier.UpIn, "up_out": ql.Barrier.UpOut}
        for opt in ("call", "put"):
            for K in (90.0, 110.0):
                for name, H in (("down_in", 85.0), ("down_out", 95.0), ("up_in", 105.0), ("up_out", 120.0)):
                    inst = ql.BarrierOption(types[name], H, rebate, ql.PlainVanillaPayoff(kind(opt), K), ql.EuropeanExercise(date(days)))
                    inst.setPricingEngine(ql.AnalyticBarrierEngine(process(S, r, q, sig)))
                    self.close(self.o.barrier(S, K, H, T, r, sig, name, opt, q, rebate), inst.NPV(), msg=f"{name} {opt} K={K} H={H}")

    def test_barrier_rebates(self) -> None:
        S, K, days, r, sig, q, rebate = 100.0, 100.0, 365, 0.05, 0.25, 0.0, 3.0
        T = days / 365
        for name, H, qtype in (("down_out", 90.0, ql.Barrier.DownOut), ("up_out", 115.0, ql.Barrier.UpOut),
                               ("down_in", 90.0, ql.Barrier.DownIn), ("up_in", 115.0, ql.Barrier.UpIn)):
            inst = ql.BarrierOption(qtype, H, rebate, ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(date(days)))
            inst.setPricingEngine(ql.AnalyticBarrierEngine(process(S, r, q, sig)))
            self.close(self.o.barrier(S, K, H, T, r, sig, name, "call", q, rebate), inst.NPV(), msg=f"rebate {name}")

    def test_lookbacks(self) -> None:
        S, days, r, sig, q = 100.0, 182, 0.05, 0.3, 0.01
        T = days / 365
        for opt, extreme in (("call", 95.0), ("put", 108.0)):
            inst = ql.ContinuousFloatingLookbackOption(extreme, ql.FloatingTypePayoff(kind(opt)), ql.EuropeanExercise(date(days)))
            inst.setPricingEngine(ql.AnalyticContinuousFloatingLookbackEngine(process(S, r, q, sig)))
            self.close(self.o.lookback_floating(S, extreme, T, r, sig, opt, q), inst.NPV(), msg=f"floating {opt}")
        for opt, K, extreme in (("call", 105.0, 102.0), ("call", 95.0, 103.0), ("put", 95.0, 97.0), ("put", 105.0, 96.0)):
            inst = ql.ContinuousFixedLookbackOption(extreme, ql.PlainVanillaPayoff(kind(opt), K), ql.EuropeanExercise(date(days)))
            inst.setPricingEngine(ql.AnalyticContinuousFixedLookbackEngine(process(S, r, q, sig)))
            self.close(self.o.lookback_fixed(S, K, extreme, T, r, sig, opt, q), inst.NPV(), msg=f"fixed {opt} K={K} extreme={extreme}")

    def test_forward_start(self) -> None:
        S, alpha, start_days, days, r, sig, q = 100.0, 1.05, 91, 365, 0.04, 0.25, 0.015
        for opt in ("call", "put"):
            inst = ql.ForwardVanillaOption(alpha, date(start_days), ql.PlainVanillaPayoff(kind(opt), S), ql.EuropeanExercise(date(days)))
            inst.setPricingEngine(ql.ForwardEuropeanEngine(process(S, r, q, sig)))
            self.close(self.o.forward_start(S, alpha, start_days / 365, days / 365, r, sig, opt, q), inst.NPV(), msg=f"forward start {opt}")

    def test_margrabe(self) -> None:
        S1, S2, days, r, s1, s2, rho, q1, q2 = 100.0, 95.0, 365, 0.04, 0.25, 0.2, 0.4, 0.01, 0.02
        inst = ql.MargrabeOption(1, 1, ql.EuropeanExercise(date(days)))
        inst.setPricingEngine(ql.AnalyticEuropeanMargrabeEngine(process(S1, r, q1, s1), process(S2, r, q2, s2), rho))
        self.close(self.o.margrabe(S1, S2, days / 365, s1, s2, rho, q1, q2), inst.NPV(), msg="margrabe")

    def test_geske_compound(self) -> None:
        S, X1, X2, d1, d2, r, sig, q = 100.0, 100.0, 8.0, 91, 365, 0.05, 0.25, 0.01
        kinds = {"call_on_call": (ql.Option.Call, ql.Option.Call), "put_on_call": (ql.Option.Put, ql.Option.Call),
                 "call_on_put": (ql.Option.Call, ql.Option.Put), "put_on_put": (ql.Option.Put, ql.Option.Put)}
        for name, (mother, daughter) in kinds.items():
            inst = ql.CompoundOption(ql.PlainVanillaPayoff(mother, X2), ql.EuropeanExercise(date(d1)),
                                     ql.PlainVanillaPayoff(daughter, X1), ql.EuropeanExercise(date(d2)))
            inst.setPricingEngine(ql.AnalyticCompoundOptionEngine(process(S, r, q, sig)))
            mine = self.o.geske_compound(S, K_outer=X2, K_inner=X1, T_outer=d1 / 365, T_inner=d2 / 365, r=r, sigma=sig,
                                         kind=name, q=q)
            self.close(mine, inst.NPV(), rel=1e-5, msg=name)

    def test_kirk(self) -> None:
        F1, F2, K, days, r, s1, s2, rho = 110.0, 100.0, 5.0, 182, 0.03, 0.3, 0.25, 0.6
        def black_process(F, sigma):
            return ql.BlackProcess(ql.QuoteHandle(ql.SimpleQuote(F)), curve(r), vol(sigma))
        for opt in ("call", "put"):
            inst = ql.BasketOption(ql.SpreadBasketPayoff(ql.PlainVanillaPayoff(kind(opt), K)), ql.EuropeanExercise(date(days)))
            inst.setPricingEngine(ql.KirkEngine(black_process(F1, s1), black_process(F2, s2), rho))
            self.close(self.o.kirk_spread(F1, F2, K, days / 365, r, s1, s2, rho, opt), inst.NPV(), msg=f"kirk {opt}")


    def test_binary_barriers(self) -> None:
        S, days, r, sig, q, cash = 100.0, 274, 0.04, 0.3, 0.01, 7.0
        T = days / 365
        types = {"down_in": ql.Barrier.DownIn, "down_out": ql.Barrier.DownOut, "up_in": ql.Barrier.UpIn, "up_out": ql.Barrier.UpOut}
        for opt in ("call", "put"):
            for K in (90.0, 110.0):
                for name, H in (("down_in", 85.0), ("down_out", 95.0), ("up_in", 105.0), ("up_out", 120.0)):
                    for payoff, ql_payoff in (("cash", ql.CashOrNothingPayoff(kind(opt), K, cash)),
                                              ("asset", ql.AssetOrNothingPayoff(kind(opt), K))):
                        inst = ql.BarrierOption(types[name], H, 0.0, ql_payoff, ql.AmericanExercise(TODAY, date(days), True))
                        inst.setPricingEngine(ql.AnalyticBinaryBarrierEngine(process(S, r, q, sig)))
                        mine = self.o.binary_barrier(S, K, H, T, r, sig, name, payoff, opt, q, cash)
                        self.close(mine, inst.NPV(), msg=f"{payoff} {name} {opt} K={K} H={H}")

    def test_one_touch(self) -> None:
        S, days, r, sig, q, cash = 100.0, 365, 0.05, 0.25, 0.02, 10.0
        for H in (80.0, 125.0):
            for pay, at_expiry in (("at_hit", False), ("at_expiry", True)):
                payoff = ql.CashOrNothingPayoff(ql.Option.Call if H > S else ql.Option.Put, H, cash)
                inst = ql.VanillaOption(payoff, ql.AmericanExercise(TODAY, date(days), at_expiry))
                inst.setPricingEngine(ql.AnalyticDigitalAmericanEngine(process(S, r, q, sig)))
                self.close(self.o.one_touch(S, H, days / 365, r, sig, pay, q, cash), inst.NPV(), msg=f"one-touch {pay} H={H}")

    def test_simple_chooser(self) -> None:
        S, K, choose_days, days, r, sig, q = 100.0, 95.0, 91, 365, 0.05, 0.3, 0.02
        inst = ql.SimpleChooserOption(date(choose_days), K, ql.EuropeanExercise(date(days)))
        inst.setPricingEngine(ql.AnalyticSimpleChooserEngine(process(S, r, q, sig)))
        self.close(self.o.simple_chooser(S, K, choose_days / 365, days / 365, r, sig, q), inst.NPV(), msg="chooser")

    def test_crr_american_against_finite_differences(self) -> None:
        S, K, days, r, sig, q = 100.0, 105.0, 365, 0.05, 0.25, 0.02
        inst = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, K), ql.AmericanExercise(TODAY, date(days)))
        inst.setPricingEngine(ql.FdBlackScholesVanillaEngine(process(S, r, q, sig), 2000, 2000))
        self.close(self.o.crr_binomial(S, K, days / 365, r, sig, 4000, "put", "american", q), inst.NPV(), rel=2e-4, msg="CRR american put")

    def test_bond_analytics(self) -> None:
        from helpers import fixed_income as fi
        dc = ql.Thirty360(ql.Thirty360.BondBasis)
        schedule = ql.Schedule(TODAY, TODAY + ql.Period(10, ql.Years), ql.Period(ql.Semiannual), ql.NullCalendar(),
                               ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False)
        bond = ql.FixedRateBond(0, 100.0, schedule, [0.045], dc)
        t, cf, _ = fi.bond_cashflows(100.0, 0.045, 10.0, 2)
        # no "simple" here: QuantLib compounds a Simple bond yield period by period, prod 1 / (1 + y dt_i), while ours is
        # the money-market discount factor 1 / (1 + y t) of each flow (checked against finite differences instead)
        for comp, freq, mine_c in ((ql.Compounded, ql.Semiannual, 2), (ql.Compounded, ql.Annual, 1),
                                   (ql.Continuous, ql.Annual, "continuous")):
            y = ql.InterestRate(0.052, dc, comp, freq)
            risk = fi.bond_risk(t, cf, 0.052, mine_c)
            self.close(risk["price"], ql.BondFunctions.cleanPrice(bond, y), msg=f"price {mine_c}")
            self.close(risk["modified"], ql.BondFunctions.duration(bond, y, ql.Duration.Modified), msg=f"modified {mine_c}")
            self.close(risk["convexity"], ql.BondFunctions.convexity(bond, y), msg=f"convexity {mine_c}")
            if comp == ql.Compounded:  # QuantLib defines Macaulay only for compounded rates (continuous: = modified)
                self.close(risk["macaulay"], ql.BondFunctions.duration(bond, y, ql.Duration.Macaulay), msg=f"macaulay {mine_c}")

    def test_day_counts(self) -> None:
        import datetime as dt
        import random
        from helpers import fixed_income as fi
        counters = {"ACT/360": ql.Actual360(), "ACT/365F": ql.Actual365Fixed(), "ACT/ACT ISDA": ql.ActualActual(ql.ActualActual.ISDA),
                    "30/360 BOND": ql.Thirty360(ql.Thirty360.BondBasis), "30E/360": ql.Thirty360(ql.Thirty360.European)}
        rnd = random.Random(3)
        pairs = [(dt.date(2024, 1, 31), dt.date(2024, 3, 31)), (dt.date(2023, 2, 28), dt.date(2024, 2, 29)),
                 (dt.date(2024, 5, 30), dt.date(2024, 8, 31)), (dt.date(2023, 12, 31), dt.date(2025, 1, 31))]
        for _ in range(200):
            a = dt.date(2019, 1, 1) + dt.timedelta(days=rnd.randrange(2500))
            pairs.append((a, a + dt.timedelta(days=rnd.randrange(1, 1500))))
        for name, counter in counters.items():
            for a, b in pairs:
                theirs = counter.yearFraction(ql.Date(a.day, a.month, a.year), ql.Date(b.day, b.month, b.year))
                self.assertAlmostEqual(fi.year_fraction(a, b, name), theirs, places=13, msg=f"{name} {a} {b}")

    def test_fx_deltas(self) -> None:
        from helpers import fx
        S, T, rd, rf, sig = 1.10, 0.5, 0.05, 0.03, 0.12
        types = {"spot": ql.DeltaVolQuote.Spot, "forward": ql.DeltaVolQuote.Fwd,
                 "spot_premium_adjusted": ql.DeltaVolQuote.PaSpot, "forward_premium_adjusted": ql.DeltaVolQuote.PaFwd}
        for name, qtype in types.items():
            for opt, K in (("call", 1.15), ("put", 1.05)):
                calc = ql.BlackDeltaCalculator(kind(opt), qtype, S, math.exp(-rd * T), math.exp(-rf * T), sig * math.sqrt(T))
                self.close(fx.fx_delta(S, K, T, rd, rf, sig, opt, name), calc.deltaFromStrike(K), rel=1e-10, msg=f"delta {name} {opt}")
                d = fx.fx_delta(S, K, T, rd, rf, sig, opt, name)
                self.close(fx.fx_strike_from_delta(d, S, T, rd, rf, sig, opt, name), calc.strikeFromDelta(d), rel=1e-8,
                           msg=f"strike {name} {opt}")


if __name__ == "__main__":
    unittest.main()
