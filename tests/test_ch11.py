"""Smoke tests: every Chapter 11 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import random
import runpy
from fractions import Fraction as F

import numpy as np
import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch11_word_problems_modeling"


def load(name):
    spec = importlib.util.spec_from_file_location(f"ch11_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_word_problems")
lab2 = load("lab2_fitting_models")
lab3 = load("lab3_optimization_constraints")
lab4 = load("lab4_ai_modeling")


def test_labs_run():
    for name in ("lab1_word_problems", "lab2_fitting_models",
                 "lab3_optimization_constraints", "lab4_ai_modeling"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_textbook_problems():
    assert lab1.linear_cost(3, 2, 10) == 23 and lab1.linear_cost(5000, 200, 12) == 7400
    assert [lab1.phone_plan(x) for x in (3, 5, 8)] == [20, 20, 32]
    assert lab1.meeting_time(300, 50, 70) == F(5, 2)
    assert lab1.catch_up_time(120, 80, 60) == 6
    assert lab1.round_trip_speed(60, 40) == 48
    assert lab1.combined_time(5, 3) == F(15, 8) and lab1.combined_time(4, -6) == 12
    assert lab1.break_even(12000, 25, 10) == 800
    assert lab1.mixture_amount(4, F(1, 10), F(1, 2), F(1, 4)) == F(12, 5)
    # practice problems of the chapter
    assert 30 * 3 + F(1, 5) * 150 == 120
    assert s.l1_combined_time([4, -6]) == 12
    assert 1000 + 500 * 9 == 5500


def test_l1_combined_time():
    assert s.l1_combined_time([5, 3]) == F(15, 8)
    assert s.l1_combined_time([5, 3, 6]) == F(10, 7)
    assert s.l1_combined_time([4]) == 4
    with pytest.raises(ValueError):
        s.l1_combined_time([6, -6])
    with pytest.raises(ValueError):
        s.l1_combined_time([4, -3])


def test_l2_mixture():
    x = s.l2_mixture_amount(4, F(1, 10), F(1, 2), F(1, 4))
    assert x == F(12, 5) and F(1, 10) * 4 + F(1, 2) * x == F(1, 4) * (4 + x)
    assert s.l2_mixture_amount(5, F(1, 5), F(3, 5), F(1, 5)) == 0
    rng = random.Random(2)
    for _ in range(100):
        c, a = sorted(rng.sample(range(1, 90), 2))
        t = rng.randint(c, a - 1)
        v = rng.randint(1, 20)
        x = s.l2_mixture_amount(v, F(c, 100), F(a, 100), F(t, 100))
        assert F(c, 100) * v + F(a, 100) * x == F(t, 100) * (v + x)
    with pytest.raises(ValueError):
        s.l2_mixture_amount(4, F(1, 10), F(1, 2), F(3, 4))
    with pytest.raises(ValueError):
        s.l2_mixture_amount(4, F(1, 10), F(1, 2), F(1, 2))


def test_l3_percent_chain():
    vals, net = s.l3_percent_chain(100, [-20, 20])
    assert vals == [100, 80, 96] and net == -4
    vals, net = s.l3_percent_chain(1000, [10, 10, -10])
    assert vals == [1000, 1100, 1210, 1089] and net == F(89, 10)
    vals, net = s.l3_percent_chain(50, [])
    assert vals == [50] and net == 0
    assert s.l3_percent_chain(80, [25])[0][-1] == 100


def test_l4_solve_2x2():
    assert s.l4_solve_2x2(1, 1, 100, 12, 7, 1000) == (60, 40)
    rng = random.Random(5)
    for _ in range(200):
        a1, b1, a2, b2 = (rng.randint(-9, 9) for _ in range(4))
        c1, c2 = rng.randint(-20, 20), rng.randint(-20, 20)
        if a1 * b2 - a2 * b1 == 0:
            with pytest.raises(ValueError):
                s.l4_solve_2x2(a1, b1, c1, a2, b2, c2)
            continue
        x, y = s.l4_solve_2x2(a1, b1, c1, a2, b2, c2)
        assert a1 * x + b1 * y == c1 and a2 * x + b2 * y == c2
    assert lab1.solve_2x2(1, 1, 100, 12, 7, 1000) == (60, 40)


def test_l5_fit_line():
    x = np.arange(12)
    y = 5000 + 200 * x
    m, b, r2 = s.l5_fit_line(x, y)
    assert math.isclose(m, 200) and math.isclose(b, 5000) and math.isclose(r2, 1.0)
    rng = np.random.default_rng(4)
    y = 3 * x - 7 + rng.normal(0, 2, 12)
    m, b, r2 = s.l5_fit_line(x, y)
    assert np.allclose([m, b], np.polyfit(x, y, 1)) and 0 < r2 < 1
    assert np.allclose(lab2.fit_line(x, y), (m, b, r2))
    # a line through curved data: good R^2 but bad extrapolation
    xs = np.arange(1, 11)
    m, b, r2 = s.l5_fit_line(xs, xs ** 2)
    assert r2 > 0.9 and m * 20 + b < 0.6 * 400


def test_l6_bigram():
    toks = "the cat sat on the mat the cat ate the fish".split()
    model = s.l6_bigram_model(toks)
    assert model["the"] == {"cat": 0.5, "mat": 0.25, "fish": 0.25}
    assert all(math.isclose(sum(row.values()), 1.0) for row in model.values())
    assert math.isclose(s.l6_sentence_probability(model, ["the", "cat", "sat"]), 0.25)
    assert s.l6_sentence_probability(model, ["the", "dog"]) == 0.0
    assert lab4.bigram_model(toks) == model


def test_fitting_models():
    t = np.arange(12)
    users = 1000 * 2.0 ** t
    a, g, r2 = lab2.fit_exponential(t, users)
    assert math.isclose(a, 1000) and math.isclose(g, 2) and math.isclose(r2, 1.0)
    assert lab2.fit_line(t, users)[2] < 0.8          # a line is a poor model of doubling


def test_optimization():
    assert lab3.vertex(-2, 100, 0) == (25.0, 1250.0)
    assert lab3.fence_area(25) == 1250
    t, h = lab3.vertex(-4.9, 20, 1.5)
    assert math.isclose(t, 20 / 9.8) and math.isclose(h, 1.5 + 400 / 19.6)
    land = (20 + math.sqrt(400 + 4 * 4.9 * 1.5)) / 9.8
    assert abs(lab3.projectile(land)) < 1e-9
    assert lab3.best_purchase(100, 3, 5, 4) == (26, 4, 98)
    sq = [(0, 0), (0, 1), (1, 1), (1, 0)]
    assert math.isclose(lab3.best_tour(sq)[1], 4) and math.isclose(lab3.nearest_neighbour(sq)[1], 4)
    pts = [(0, 0), (3, 4), (6, 0), (3, -4), (3, 0)]
    assert lab3.best_tour(pts)[1] <= lab3.nearest_neighbour(pts)[1] + 1e-12
    assert math.factorial(14) // 2 == 43_589_145_600


def test_ai_helpers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = 4 + 2 * X[:, 0] - 3 * X[:, 1]
    assert np.allclose(lab4.fit_linear_model(X, y), [4, 2, -3])
    assert math.isclose(lab4.two_proportion_z(120, 1000, 150, 1000), 1.9627, abs_tol=1e-3)
    d, usd = lab4.training_cost(7e9, 1e12, 256, 3e14, 0.40, 2.0)
    d2, usd2 = lab4.training_cost(7e9, 1e12, 512, 3e14, 0.40, 2.0)
    assert math.isclose(d, 15.82, abs_tol=0.01) and math.isclose(d2, d / 2) and math.isclose(usd, usd2)
