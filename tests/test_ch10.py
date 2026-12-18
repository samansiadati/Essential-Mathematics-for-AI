"""Smoke tests: every Chapter 10 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import random
import runpy
from fractions import Fraction

import numpy as np
import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch10_sequences_and_series"


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch10_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_sequences")
lab2 = load("lab2_series_convergence")
lab3 = load("lab3_ai_sequences")
lab4 = load("lab4_sequences_in_data")


def test_labs_run():
    for name in ("lab1_sequences", "lab2_series_convergence",
                 "lab3_ai_sequences", "lab4_sequences_in_data"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_formulas_match_loops():
    F = Fraction
    for a1, d, n in [(1, 1, 100), (100, 10, 12), (F(2), F(1, 2), 20), (-5, 3, 9)]:
        assert lab1.arithmetic_sum(a1, d, n) == sum(lab1.arithmetic_term(a1, d, k) for k in range(1, n + 1))
    assert lab1.arithmetic_sum(1, 1, 100) == 5050
    assert lab1.geometric_sum(1, 2, 10) == 1023
    assert lab1.geometric_term(1000, 2, 11) == 1024000
    for k in range(1, 40):
        assert lab1.fibonacci(k) == lab1.binet(k)
    assert [lab1.fibonacci(k) for k in range(1, 11)] == [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    assert lab1.sigma(lambda k: k ** 2, 1, 10) == 385


def test_l1_classify():
    F = Fraction
    assert s.l1_classify([2, 5, 8, 11]) == {"arithmetic": 3}
    assert s.l1_classify([3, 6, 12, 24]) == {"geometric": 2}
    assert s.l1_classify([1, 4, 9, 16]) == {}
    assert s.l1_classify([5, 5, 5]) == {"arithmetic": 0, "geometric": 1}
    assert s.l1_classify([8, 4, 2, 1]) == {"geometric": F(1, 2)}
    assert s.l1_classify([0, 0, 0]) == {"arithmetic": 0}            # zeros: no ratio
    assert s.l1_classify([F(1, 3), F(2, 3), F(4, 3)]) == {"geometric": 2}
    assert lab1.classify([2, 5, 8, 11]) == s.l1_classify([2, 5, 8, 11])
    with pytest.raises(ValueError):
        s.l1_classify([1, 2])


def test_l2_geometric_sum():
    rng = random.Random(1)
    for _ in range(300):
        a1, r, n = rng.randint(-9, 9), rng.choice([-3, -2, -1, 1, 2, 3, Fraction(1, 2)]), rng.randint(1, 15)
        brute = sum(Fraction(a1) * Fraction(r) ** k for k in range(n))
        assert s.l2_geometric_sum(a1, r, n) == brute
    assert s.l2_geometric_sum(7, 1, 5) == 35 and s.l2_geometric_sum(1, 3, 5) == 121


def test_l3_terms_needed():
    assert s.l3_terms_needed(1, 0.5, 1e-6) == 21
    assert s.l3_terms_needed(0.3, 0.1, 1e-6) == 6
    assert lab2.terms_needed(1, -0.9, 1e-6) == s.l3_terms_needed(1, -0.9, 1e-6) == 126
    for a1, r, eps in [(1, 0.5, 1e-3), (2, -0.7, 1e-8), (5, 0.99, 1e-4), (0.1, 0.1, 1e-12)]:
        n = s.l3_terms_needed(a1, r, eps)
        err = lambda m: abs(a1 * r ** m / (1 - r))
        assert err(n) < eps and (n == 1 or err(n - 1) >= eps)
    with pytest.raises(ValueError):
        s.l3_terms_needed(1, 1, 1e-3)


def test_l4_discounted_return():
    assert math.isclose(s.l4_discounted_return([1, 0, 0, 5], 0.9), 4.645)
    assert s.l4_effective_horizon(0.9) == 29 and s.l4_effective_horizon(0.99) == 299
    assert s.l4_effective_horizon(0.9, 0.5) == 7
    assert lab3.effective_horizon(0.9) == 29
    assert math.isclose(lab3.constant_reward_value(1, 0.99), 100)
    # a long constant-reward return approaches r / (1 - gamma)
    assert abs(s.l4_discounted_return([1] * 2000, 0.99) - 100) < 1e-6


def test_l5_ema():
    assert np.allclose(s.l5_ema([1] * 6, 0.9), 1.0)                       # corrected: exactly 1
    assert np.allclose(s.l5_ema([1] * 3, 0.9, bias_correction=False), [0.1, 0.19, 0.271])
    x = np.random.default_rng(3).normal(size=20)
    t = len(x)
    direct = (1 - 0.9) * sum(0.9 ** (t - k) * x[k - 1] for k in range(1, t + 1))
    assert math.isclose(s.l5_ema(x, 0.9, bias_correction=False)[-1], direct)
    assert np.allclose(s.l5_ema(x, 0.9), lab3.ema(x, 0.9))


def test_l6_loan_schedule():
    pay, rows = s.l6_loan_schedule(10000, 0.06, 12)
    assert math.isclose(pay, 860.664, abs_tol=1e-3)
    assert abs(rows[-1][3]) < 1e-6 and len(rows) == 12
    assert math.isclose(sum(r[2] for r in rows), 10000)                  # principal repaid in full
    assert math.isclose(sum(r[1] for r in rows), 12 * pay - 10000)       # interest = payments - principal
    assert math.isclose(sum(pay * 1.005 ** -k for k in range(1, 13)), 10000)
    pay0, rows0 = s.l6_loan_schedule(1200, 0.0, 12)
    assert pay0 == 100 and all(r[1] == 0 for r in rows0)
    assert math.isclose(lab4.loan_payment(10000, 0.06, 12), pay)


def test_series_helpers():
    F = Fraction
    assert lab2.geometric_series_sum(1, F(1, 2)) == 2
    assert lab2.geometric_series_sum(F(3, 10), F(1, 10)) == F(1, 3)
    with pytest.raises(ValueError):
        lab2.geometric_series_sum(1, -1)
    assert lab2.repeating_decimal("", "9") == 1 and lab2.repeating_decimal("", "27") == F(3, 11)
    assert lab2.repeating_decimal("1", "6") == F(1, 6)
    assert math.isclose(lab2.harmonic(1000), 7.485470860550345)
    assert lab2.ratio_estimate(lambda n: F(3 ** n, n * n)) > 1.01
    assert lab2.ratio_estimate(lambda n: F(1, math.factorial(n))) < 0.01


def test_ai_helpers():
    w = lab3.pe_frequencies(8)
    assert np.allclose(w, [1, 0.1, 0.01, 0.001]) and np.allclose(w[1:] / w[:-1], 0.1)
    assert np.all(np.abs(lab3.sinusoidal_pe(50, 16)) <= 1)
    assert lab3.steps_to_tolerance(2.0, 0.1) == 62
    assert lab3.steps_to_tolerance(2.0, 1.0) is None and lab3.steps_to_tolerance(2.0, 1.1) is None
    assert np.allclose(lab3.warmup(0.001, 5, 0), 0.0002)
    assert lab3.step_decay(0.1, 0.5, 10, 25) == 0.025


def test_data_helpers():
    x = np.array([2.0, 4, 6, 8, 10])
    assert np.allclose(lab4.moving_average(x, 3), [4, 6, 8])
    assert np.allclose(lab4.moving_average(x, 2), np.convolve(x, [0.5, 0.5], "valid"))
    g, c = lab4.fit_growth_rate(100 * 1.05 ** np.arange(20))
    assert math.isclose(g, 1.05) and math.isclose(c, 100)
    assert math.isclose(lab4.doubling_time(0.06), 11.8957, abs_tol=1e-3)
    assert math.isclose(lab4.future_value(100, 0.005, 12), 1233.5562, abs_tol=1e-3)
    assert lab4.future_value(100, 0, 12) == 1200
