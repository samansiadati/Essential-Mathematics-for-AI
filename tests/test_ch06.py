"""Smoke tests: every Chapter 6 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import runpy

import matplotlib
matplotlib.use("Agg")                       # no window when testing

import numpy as np
import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch06_functions_graphs"


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch06_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_functions")
lab2 = load("lab2_plotting")
lab3 = load("lab3_transformations_rates")
lab4 = load("lab4_activations_losses")


def test_labs_run(tmp_path):
    for name in ("lab1_functions", "lab3_transformations_rates",
                 "lab4_activations_losses"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")
    lab2.main(out_dir=tmp_path)             # plotting lab writes four PNG files
    assert len(list(tmp_path.glob("*.png"))) == 4


def test_l1_compose():
    f, g = (lambda x: 2 * x + 1), (lambda x: x ** 2)
    assert s.l1_compose(f, g)(2) == 9 and s.l1_compose(g, f)(2) == 25
    assert s.l1_compose()(5) == 5                          # empty composition
    assert s.l1_compose(f, g, abs)(-3) == 19
    assert lab1.compose(f, g)(2) == 9


def test_l2_is_function():
    assert not s.l2_is_function([(0, 1), (0, -1), (1, 0)])
    assert s.l2_is_function([(x, x * x) for x in range(-3, 4)])
    assert s.l2_is_function([(1, 2), (1, 2)])
    assert s.l2_is_function([])


def test_l3_rates():
    sq = lambda x: x * x
    assert s.l3_average_rate(sq, 1, 3) == 4
    assert math.isclose(s.l3_average_rate(sq, 1, 1.001), 2.001, rel_tol=1e-9)
    assert math.isclose(s.l3_slope_at(sq, 1), 2.0, rel_tol=1e-6)
    sig = lambda x: 1 / (1 + math.exp(-x))
    assert math.isclose(s.l3_slope_at(sig, 0), 0.25, rel_tol=1e-6)
    with pytest.raises(ValueError):
        s.l3_average_rate(sq, 2, 2)


def test_l4_numeric_inverse():
    sig = lambda x: 1 / (1 + math.exp(-x))
    for p in (0.1, 0.5, 0.8, 0.99):
        x = s.l4_numeric_inverse(sig, p, -20, 20)
        assert math.isclose(x, math.log(p / (1 - p)), abs_tol=1e-9)
    assert math.isclose(s.l4_numeric_inverse(math.exp, 10, -5, 5), math.log(10),
                        abs_tol=1e-9)
    with pytest.raises(ValueError):
        s.l4_numeric_inverse(sig, 2.0, -20, 20)


def test_l5_softmax_temperature():
    p = s.l5_softmax_temperature([2, 1, 0], 1)
    assert [round(v, 4) for v in p] == [0.6652, 0.2447, 0.09]
    assert [round(v, 4) for v in s.l5_softmax_temperature([2, 1, 0], 0.5)] == \
        [0.8668, 0.1173, 0.0159]
    assert math.isclose(sum(s.l5_softmax_temperature([1000, 1001], 1)), 1.0)
    assert np.allclose(s.l5_softmax_temperature([2, 1, 0], 1),
                       lab3.softmax_temperature([2, 1, 0], 1))
    hot = s.l5_softmax_temperature([2, 1, 0], 1000)
    assert max(hot) - min(hot) < 0.01                       # nearly uniform
    with pytest.raises(ValueError):
        s.l5_softmax_temperature([1, 2], 0)


def test_l6_transform_vertex():
    sq = lambda x: x ** 2
    g = s.l6_transform(sq, a=-2, h=1, k=3)
    assert g(1) == 3 and g(0) == 1 and g(2) == 1
    g = s.l6_transform(sq, a=1, h=2, k=3)
    xs = np.linspace(-5, 9, 2001)
    assert min(g(x) for x in xs) == 3 and g(2) == 3
    assert s.l6_transform(sq)(3) == 9                        # defaults: identity
    assert lab3.transform(sq, h=2, k=3)(4) == s.l6_transform(sq, h=2, k=3)(4)


def test_lab_helpers():
    assert lab1.is_odd(math.tanh, [0.5, 1, 2])
    assert lab1.is_even(lambda x: x ** 2, [1, 2, 3])
    assert not lab1.in_domain(lambda x: math.sqrt(x - 2), 0)
    assert lab4.cross_entropy(0.5) == pytest.approx(math.log(2))
    assert lab4.gaussian_pdf(0, 0, 0.1) == pytest.approx(3.98942, abs=1e-4)
    assert lab4.positional_encoding(0, 4) == [0.0, 1.0, 0.0, 1.0]
