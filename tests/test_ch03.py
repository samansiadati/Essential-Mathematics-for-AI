"""Smoke tests: every Chapter 3 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import runpy
from fractions import Fraction

CH = (pathlib.Path(__file__).resolve().parents[1]
      / "ch03_fractions_decimals_percents")


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch03_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_fractions")
lab2 = load("lab2_decimals")
lab3 = load("lab3_floating_point")
lab4 = load("lab4_percents_and_ai")


def test_labs_run():
    for name in ("lab1_fractions", "lab2_decimals",
                 "lab3_floating_point", "lab4_percents_and_ai"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_gcd_and_simplify():
    for a in range(-30, 31):
        for b in list(range(-12, 0)) + list(range(1, 13)):
            n, d = s.l1_simplify(a, b)
            assert d > 0 and Fraction(n, d) == Fraction(a, b)
            assert math.gcd(n, d) == 1
            assert (n, d) == lab1.simplify(a, b)


def test_decimal_expansion_round_trip():
    for a in range(0, 40):
        for b in range(1, 40):
            i, non, rep = s.l2_decimal_expansion(a, b)
            assert int(i) + s.l3_repeating_to_fraction(non, rep) == Fraction(a, b)
            assert (i, non, rep) == lab2.decimal_expansion(a, b)


def test_known_expansions():
    assert s.l2_decimal_expansion(1, 6) == ("0", "1", "6")
    assert s.l2_decimal_expansion(1, 7) == ("0", "", "142857")
    assert s.l2_decimal_expansion(3, 40) == ("0", "075", "")
    assert s.l3_repeating_to_fraction("", "27") == Fraction(3, 11)
    assert s.l3_repeating_to_fraction("08", "3") == Fraction(1, 12)
    assert s.l3_repeating_to_fraction("", "9") == 1


def test_percent_functions():
    assert math.isclose(s.l4_percent_change(0.5, 0.44), -12.0)
    assert math.isclose(s.l4_net_change([50, -50]), -25.0)
    assert math.isclose(s.l4_net_change([-10] * 5), -40.951, abs_tol=1e-3)


def test_metrics():
    m = s.l5_metrics(40, 10, 20, 930)
    assert math.isclose(m["accuracy"], 0.97)
    assert math.isclose(m["f1"], 80 / 110)
    assert math.isclose(m["baseline"], 0.94)
    assert s.l5_metrics(0, 0, 0, 0)["precision"] == 0.0
    assert lab4.metrics(30, 20, 10, 140)["baseline"] == 0.8


def test_terminating_rule():
    assert [n for n in range(1, 21) if s.l6_is_terminating(1, n)] == \
        [1, 2, 4, 5, 8, 10, 16, 20]
    # base 2 predicts exactly which 1/n are stored exactly as floats
    for n in range(1, 65):
        exact = Fraction(1 / n) == Fraction(1, n)
        assert s.l6_is_terminating(1, n, 2) == exact
        assert lab3.exactly_representable(1, n) == exact


def test_split_sizes():
    assert lab4.split_sizes(10000, (0.7, 0.15, 0.15)) == (7000, 1500, 1500)
    assert lab4.split_sizes(1234, (0.8, 0.2)) == (987, 247)
    assert lab4.split_sizes(2500, (0.7, 0.2, 0.1)) == (1750, 500, 250)
    assert lab4.split_sizes(1001, (0.8, 0.2)) == (800, 201)
