"""Smoke tests: every Chapter 5 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import random
import runpy
from fractions import Fraction

import numpy as np
import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch05_basic_algebra"


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch05_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_expressions")
lab2 = load("lab2_linear_equations")
lab3 = load("lab3_systems")
lab4 = load("lab4_quadratics")


def test_labs_run():
    for name in ("lab1_expressions", "lab2_linear_equations",
                 "lab3_systems", "lab4_quadratics"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_horner_matches_power_form():
    random.seed(0)
    for _ in range(50):
        coeffs = [random.randint(-9, 9) for _ in range(5)]
        x = random.randint(-5, 5)
        direct = sum(c * x ** (len(coeffs) - 1 - i) for i, c in enumerate(coeffs))
        assert s.l1_horner(coeffs, x) == direct == lab1.horner(coeffs, x)
    assert s.l1_horner([3, -2, 5], -2) == 21


def test_l2_linear():
    assert s.l2_solve_linear(5, 10, 3, -2) == -6
    assert s.l2_solve_linear(3, -6, 0, 0) == 2
    assert s.l2_solve_linear(2, 1, 2, 5) == "no solution"
    assert s.l2_solve_linear(2, 2, 2, 2) == "all real numbers"
    assert s.l2_solve_linear(Fraction(1, 3), Fraction(1, 2), 0, Fraction(5, 6)) == 1
    assert s.l2_solve_linear(5, 10, 3, -2) == lab2.solve_linear(5, 10, 3, -2)


def test_l3_systems():
    assert s.l3_solve_2x2(1, 1, 5, 2, -1, 1) == ("unique", (2, 3))
    assert s.l3_solve_2x2(3, 4, 12, 1, -2, 1) == ("unique", (Fraction(14, 5), Fraction(9, 10)))
    assert s.l3_solve_2x2(1, 2, 3, 2, 4, 7) == ("none", None)
    assert s.l3_solve_2x2(1, 2, 3, 2, 4, 6) == ("infinite", None)
    assert s.l3_solve_2x2(0, 0, 5, 1, 1, 1) == ("none", None)      # 0 = 5
    assert s.l3_solve_2x2(0, 0, 0, 0, 0, 0) == ("infinite", None)
    assert s.l3_solve_2x2(0, 0, 0, 1, 1, 1) == ("infinite", None)


def test_l3_agrees_with_numpy():
    random.seed(1)
    for _ in range(50):
        a, b, c, d, e, f = (random.randint(-6, 6) for _ in range(6))
        kind, sol = s.l3_solve_2x2(a, b, e, c, d, f)
        if kind == "unique":
            x, y = np.linalg.solve([[a, b], [c, d]], [e, f])
            assert math.isclose(float(sol[0]), x, abs_tol=1e-9)
            assert math.isclose(float(sol[1]), y, abs_tol=1e-9)
        else:
            assert a * d - b * c == 0


def test_l4_fit_line():
    assert s.l4_fit_line((1, 3), (3, 7)) == (2, 1)
    assert s.l4_fit_line((2, 5), (4, 1)) == (-2, 9)
    with pytest.raises(ValueError):
        s.l4_fit_line((1, 2), (1, 5))


def test_l5_roots():
    r = sorted(s.l5_quadratic_roots(1, -5, 6))
    assert r == [2.0, 3.0]
    r = s.l5_quadratic_roots(1, 2, 5)
    assert sorted(r, key=lambda z: z.imag) == [complex(-1, -2), complex(-1, 2)]
    big, small = s.l5_quadratic_roots(1, -1e8, 1)
    assert math.isclose(small, 1e-8, rel_tol=1e-12)          # naive gives 7.45e-9
    assert math.isclose(big * small, 1.0, rel_tol=1e-12)
    assert abs(lab4.roots_naive(1, -1e8, 1)[1] - 1e-8) > 1e-9  # naive is wrong
    for a, b, c in ((2, 4, -6), (1, -6, 9), (3, -2, -1)):
        for r in s.l5_quadratic_roots(a, b, c):
            assert abs(a * r * r + b * r + c) < 1e-9
    with pytest.raises(ValueError):
        s.l5_quadratic_roots(0, 1, 1)


def test_l6_gradient_descent():
    ws = s.l6_gradient_descent(2, -8, 9, 0.0, 0.1, 5)
    assert [round(w, 4) for w in ws] == [0.0, 0.8, 1.28, 1.568, 1.7408, 1.8445]
    errors = [2 - w for w in ws]
    for e0, e1 in zip(errors, errors[1:]):
        assert math.isclose(e1, 0.6 * e0)                   # factor 1 - 2*a*lr
    diverging = s.l6_gradient_descent(2, -8, 9, 0.0, 0.6, 20)
    assert abs(diverging[-1] - 2) > abs(diverging[0] - 2)
    assert lab4.gradient_descent(2, -8, 9, 0.0, 0.1, 5) == ws


def test_vertex_and_discriminant():
    assert lab4.vertex(1, -5, 6) == (2.5, -0.25)
    assert lab4.discriminant_type(1, 2, 5) == "two complex roots"
    assert lab4.discriminant_type(1, -6, 9) == "one repeated real root"
