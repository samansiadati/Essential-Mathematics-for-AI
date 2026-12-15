"""Smoke tests: every Chapter 7 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import runpy

import numpy as np
import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch07_algebraic_manipulations"


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch07_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_expand_factor")
lab2 = load("lab2_rational_equations")
lab3 = load("lab3_inequalities")
lab4 = load("lab4_algebra_in_ai")


def test_labs_run():
    for name in ("lab1_expand_factor", "lab2_rational_equations",
                 "lab3_inequalities", "lab4_algebra_in_ai"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_l1_identities():
    good = [(lambda t: (t + 3) * (t - 5), lambda t: t * t - 2 * t - 15),
            (lambda t: (t * t - 9) / (t - 3), lambda t: t + 3),
            (lambda t: math.sqrt(t * t), abs)]
    bad = [(lambda t: (t + 3) * (t - 5), lambda t: t * t - 15),
           (lambda t: (t + 2) ** 2, lambda t: t * t + 4),
           (lambda t: math.sqrt(t * t), lambda t: t)]
    for f, g in good:
        assert s.l1_is_identity(f, g) and lab1.is_identity(f, g)
    for f, g in bad:
        assert not s.l1_is_identity(f, g)
    assert not s.l1_is_identity(lambda t: 1 / 0, lambda t: 1)    # nothing testable


def test_l2_valid_solutions():
    assert s.l2_valid_solutions(lambda t: math.sqrt(t + 2) - t, [-1.0, 2.0]) == [2.0]
    res = lambda t: t / (t - 2) - (2 / (t - 2) + 3)
    assert s.l2_valid_solutions(res, [2.0]) == []
    res = lambda t: 1 / t + 1 / (t + 1) - 5 / 6
    assert s.l2_valid_solutions(res, [-0.6, 2.0]) == [-0.6, 2.0]
    assert lab2.valid_solutions(res, [2.0, 7.0]) == [2.0]


def test_l3_inequalities():
    inf = math.inf
    assert s.l3_solve_linear_inequality(-2, 0, 6, ">") == (-inf, -3.0, False, False)
    assert s.l3_solve_linear_inequality(5, -4, 16, "<=") == (-inf, 4.0, False, True)
    assert s.l3_solve_linear_inequality(2, 1, 7, ">=") == (3.0, inf, True, False)
    assert s.l3_solve_linear_inequality(0, 1, 5, "<") == "all real numbers"
    assert s.l3_solve_linear_inequality(0, 9, 5, "<") == "no solution"
    for a in (-3, -1, 2, 4):                      # agrees with brute force
        for op in ("<", "<=", ">", ">="):
            iv = s.l3_solve_linear_inequality(a, 1, 5, op)
            ref = {"<": lambda v: v < 5, "<=": lambda v: v <= 5,
                   ">": lambda v: v > 5, ">=": lambda v: v >= 5}[op]
            for x in np.linspace(-10, 10, 41):
                assert lab3.in_interval(x, iv) == ref(a * x + 1)


def test_l4_least_squares():
    w, loss = s.l4_least_squares_slope([1, 2, 3], [2, 4, 5])
    assert math.isclose(w, 25 / 14)
    assert math.isclose(loss, 45 - 625 / 14)
    ref = np.linalg.lstsq(np.array([[1.0], [2.0], [3.0]]), [2.0, 4.0, 5.0], rcond=None)[0][0]
    assert math.isclose(w, ref)
    assert math.isclose(lab4.least_squares_slope([1, 2, 3], [2, 4, 5]), w)


def test_l5_distances():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(40, 7)), rng.normal(size=(25, 7))
    direct = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    d = s.l5_squared_distances(A, B)
    assert d.shape == (40, 25) and np.allclose(d, direct) and (d >= 0).all()
    assert s.l5_squared_distances([[1, 2]], [[4, 6]])[0, 0] == 25
    assert np.allclose(np.diag(s.l5_squared_distances(A, A)), 0, atol=1e-9)


def test_l6_welford():
    big = [1e9 + v for v in (4, 7, 13, 16)]
    assert math.isclose(s.l6_variance_welford(big), 22.5)
    assert abs(lab4.variance_naive(big) - 22.5) > 1.0          # naive fails badly
    assert math.isclose(s.l6_variance_welford([2, 4, 4, 4, 5, 5, 7, 9]), 4.0)
    rng = np.random.default_rng(2)
    data = rng.normal(3, 2, 1000)
    assert math.isclose(s.l6_variance_welford(data), np.var(data))


def test_stable_forms():
    assert lab4.log_sigmoid(-1000.0) == -1000.0
    assert math.isclose(lab4.logsumexp([1000, 1001]), 1001.3132616875182)
    assert math.isclose(lab4.softplus(0.0), math.log(2))
