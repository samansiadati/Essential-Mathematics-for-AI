"""Smoke tests: every Chapter 9 lab runs, and the solutions are correct."""
import importlib.util
import itertools
import math
import operator
import pathlib
import random
import runpy
from fractions import Fraction

import numpy as np
import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch09_inequalities_absolute_values"


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch09_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_inequalities")
lab2 = load("lab2_absolute_values")
lab3 = load("lab3_losses_regularization")
lab4 = load("lab4_inequalities_in_ai")
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def test_labs_run():
    for name in ("lab1_inequalities", "lab2_absolute_values",
                 "lab3_losses_regularization", "lab4_inequalities_in_ai"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_l1_in_region():
    tri = [(1, 1, 5, "<="), (1, 0, 0, ">="), (0, 1, 0, ">=")]
    assert s.l1_in_region((1, 1), tri) and s.l1_in_region((5, 0), tri)
    assert not s.l1_in_region((3, 3), tri) and not s.l1_in_region((-1, 2), tri)
    below = [(2, -1, -1, ">")]                                # y < 2x + 1
    assert s.l1_in_region((1, 2), below)                      # below the line
    assert not s.l1_in_region((1, 3), below)                  # ON the line: strict
    assert s.l1_in_region((1, 3), [(2, -1, -1, ">=")])        # on the line: allowed
    assert s.l1_in_region((0, 0), [])                         # no constraints
    assert lab1.satisfies((1, 2), below)


def test_lp_vertices():
    cons = [(1, 1, 5), (2, 3, 12), (-1, 0, 0), (0, -1, 0)]
    assert lab1.maximize((3, 4), cons)[0] == 17
    assert set(lab1.feasible_vertices(cons)) == {(0, 0), (0, 4), (3, 2), (5, 0)}


def test_l2_abs_equation():
    F = Fraction
    assert s.l2_solve_abs_equation(1, 0, 4) == [-4, 4]
    assert s.l2_solve_abs_equation(1, -2, 3) == [-1, 5]
    assert s.l2_solve_abs_equation(2, 1, 0) == [F(-1, 2)]
    assert s.l2_solve_abs_equation(1, 3, -2) == []
    assert s.l2_solve_abs_equation(0, 3, 3) == "all real numbers"
    assert s.l2_solve_abs_equation(0, 3, 4) == []
    for a, b, c in itertools.product((-3, 1, 2), (-2, 0, 5), (0, 1, 4)):
        for x in s.l2_solve_abs_equation(a, b, c):
            assert abs(a * x + b) == c


def test_l3_tolerance_matches_isclose():
    rng = random.Random(0)
    for _ in range(2000):
        x = rng.choice([0.0, rng.uniform(-10, 10), rng.uniform(-1e-6, 1e-6)])
        y = x + rng.uniform(-1, 1) * rng.choice([1e-10, 1e-6, 1e-3, 1])
        for rel, ab in ((1e-9, 0.0), (1e-6, 1e-9), (0.0, 1e-4)):
            assert s.l3_within_tolerance(x, y, rel, ab) == math.isclose(x, y, rel_tol=rel, abs_tol=ab)
    assert not s.l3_within_tolerance(1e-12, 0.0, rel=1e-9)
    assert s.l3_within_tolerance(1e-12, 0.0, rel=1e-9, abs_tol=1e-9)
    assert not np.isclose(2, 1, rtol=0.6, atol=0) and np.isclose(1, 2, rtol=0.6, atol=0)
    assert s.l3_within_tolerance(1, 2, rel=0.6) and s.l3_within_tolerance(2, 1, rel=0.6)


def test_l4_soft_threshold():
    assert list(s.l4_soft_threshold([-2.5, -0.5, 0.5, 3.0], 1.0)) == [-1.5, 0.0, 0.0, 2.0]
    assert float(s.l4_soft_threshold(3.0, 1.0)) == 2.0
    w = np.linspace(-6, 6, 120001)
    for z, lam in ((3.0, 1.0), (-2.2, 0.7), (0.4, 1.0), (1.0, 1.0)):
        obj = 0.5 * (w - z) ** 2 + lam * np.abs(w)
        assert abs(w[obj.argmin()] - float(s.l4_soft_threshold(z, lam))) < 1e-4
    assert not np.signbit(s.l4_soft_threshold(-0.5, 1.0))     # no negative zero
    assert np.allclose(lab3.soft_threshold([-2.5, 3.0], 1.0), [-1.5, 2.0])


def test_l5_huber():
    h = s.l5_huber([0.5, 1.0, 3.0, -3.0])
    assert np.allclose(h, [0.125, 0.5, 2.5, 2.5])
    d = 1.7                                                    # pieces agree at |e| = delta
    assert math.isclose(0.5 * d ** 2, d * (d - 0.5 * d))
    assert math.isclose(float(s.l5_huber(1.7, 1.7)), 0.5 * 1.7 ** 2)
    e = np.linspace(-5, 5, 1001)
    assert (s.l5_huber(e) <= 0.5 * e ** 2 + 1e-12).all()       # never above the square
    assert np.allclose(s.l5_huber(e), lab3.huber(e))


def _member(x, intervals):
    for lo, hi, lc, hc in intervals:
        if (x > lo or (lc and x == lo)) and (x < hi or (hc and x == hi)):
            return True
    return False


def test_l6_abs_inequality_matches_brute_force():
    xs = [Fraction(k, 4) for k in range(-80, 81)]
    for a, b, c in itertools.product((-2, -1, 0, 1, 3), (-3, 0, 2), (-1, 0, 1, 4)):
        for op in OPS:
            iv = s.l6_solve_abs_inequality(a, b, c, op)
            for x in xs:
                assert _member(x, iv) == OPS[op](abs(a * x + b), c), (a, b, c, op, x)
    assert s.l6_solve_abs_inequality(1, -2, 3, "<") == [(-1, 5, False, False)]
    assert s.l6_solve_abs_inequality(1, 0, -1, ">") == [(-math.inf, math.inf, False, False)]
    assert s.l6_solve_abs_inequality(1, 0, -1, "<") == []
    assert s.l6_solve_abs_inequality(1, 0, 0, "<=") == [(0, 0, True, True)]


def test_lab_helpers():
    m = lab4.margins((1, 1), -3, [(3, 2), (1, 1), (2, 1.5)], [1, -1, 1])
    assert list(m) == [2.0, 1.0, 0.5]
    assert math.isclose(lab4.margin_width((1, 1)), math.sqrt(2))
    hm, gm, am = lab4.means(0.8, 2 / 3)
    assert hm <= gm <= am
    assert lab4.in_interval(0.82, 0.03, 0.80) and not lab4.in_interval(0.82, 0.03, 0.86)
    assert not lab4.should_stop([1.0, 0.5, 0.25]) and lab4.should_stop([1, 1, 1, 1, 1])
    assert np.allclose(lab3.clip_by_norm([3.0, 4.0], 1.0), [0.6, 0.8])
    assert lab2.solve_abs_equation(1, -2, 3) == [-1, 5]
