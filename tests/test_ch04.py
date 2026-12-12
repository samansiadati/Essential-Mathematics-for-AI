"""Smoke tests: every Chapter 4 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import runpy
from fractions import Fraction

import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch04_ratios_proportions"


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch04_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_ratios")
lab2 = load("lab2_odds_bayes")
lab3 = load("lab3_proportions_scaling")
lab4 = load("lab4_imbalance_fairness")


def test_labs_run():
    for name in ("lab1_ratios", "lab2_odds_bayes",
                 "lab3_proportions_scaling", "lab4_imbalance_fairness"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_simplify_ratio():
    assert lab1.simplify_ratio(18, 24) == (3, 4)
    assert lab1.simplify_ratio(45, 60, 75) == (3, 4, 5)
    assert lab1.simplify_ratio(0.6, 1.5) == (2, 5)
    assert lab1.simplify_ratio(Fraction(2, 3), Fraction(5, 6)) == (4, 5)


def test_l1_combine_ratios():
    assert s.l1_combine_ratios((2, 3), (4, 5)) == (8, 12, 15)
    assert lab1.combine_ratios((2, 3), (4, 5)) == (8, 12, 15)
    assert s.l1_combine_ratios((1, 2), (2, 3)) == (1, 2, 3)


def test_l2_posterior():
    assert math.isclose(s.l2_posterior_probability(0.01, 0.9, 0.95), 18 / 117)
    assert math.isclose(lab2.posterior_probability(0.05, 0.9, 0.95),
                        s.l2_posterior_probability(0.05, 0.9, 0.95))


def test_odds_round_trip():
    for p in (0.01, 0.2, 0.5, 0.8, 0.99):
        assert math.isclose(lab2.odds_to_prob(lab2.prob_to_odds(p)), p)
        assert math.isclose(lab2.sigmoid(lab2.logit(p)), p)


def test_compare_rates_and_pooling():
    r = lab2.compare_rates(30, 100, 20, 100)
    assert math.isclose(r["relative_risk"], 1.5)
    assert math.isclose(r["odds_ratio"], (30 / 70) / (20 / 80))
    assert math.isclose(lab2.pooled_rate([3, 2], [0.9, 0.7]), 0.82)


def test_l3_letterbox():
    assert s.l3_letterbox(1920, 1080, 224) == (224, 126, 49, 49, 0, 0)
    assert s.l3_letterbox(1080, 1920, 224) == (126, 224, 0, 0, 49, 49)
    new_w, new_h, t, b, left, r = s.l3_letterbox(1000, 777, 224)
    assert new_h + t + b == 224 and new_w + left + r == 224
    assert s.l3_letterbox(1920, 1080, 224) == lab3.letterbox(1920, 1080, 224)


def test_solve_proportion():
    assert lab3.solve_proportion(a=4, b=5, d=10) == 8
    assert lab3.solve_proportion(a=5, c=10, d=12) == 6
    with pytest.raises(ValueError):
        lab3.solve_proportion(a=1, b=2)


def test_decibels():
    for ratio in (0.5, 2, 10, 100, 1000):
        assert math.isclose(lab3.from_decibels(lab3.to_decibels(ratio)), ratio)
    assert math.isclose(lab3.to_decibels(100), 20)


def test_l4_class_weights():
    for counts in ([900, 100], [700, 200, 100], [5, 5]):
        w = s.l4_class_weights(counts)
        totals = [c * x for c, x in zip(counts, w)]
        assert all(math.isclose(t, sum(counts) / len(counts)) for t in totals)
    assert [round(x, 4) for x in s.l4_class_weights([900, 100])] == [0.5556, 5.0]


def test_l5_stratified():
    assert s.l5_stratified_counts([1600, 400], 0.75) == ([1200, 300], [400, 100])
    train, val = s.l5_stratified_counts([1234, 321], 0.8)
    assert sum(train) + sum(val) == 1234 + 321


def test_l6_disparate_impact():
    ratio, diff, flagged = s.l6_disparate_impact(45, 100, 120, 200)
    assert math.isclose(ratio, 0.75) and math.isclose(diff, 15) and flagged
    ratio, diff, flagged = s.l6_disparate_impact(70, 100, 70, 100)
    assert ratio == 1.0 and not flagged
    assert s.l6_disparate_impact(0, 10, 0, 10) == (1.0, 0.0, False)
    with pytest.raises(ValueError):
        s.l6_disparate_impact(1, 0, 1, 10)
    assert lab4.disparate_impact(40, 100, 70, 100)[2] is True
