"""Smoke tests: every Chapter 2 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import random
import runpy

CH = (pathlib.Path(__file__).resolve().parents[1]
      / "ch02_arithmetic_order_of_operations")


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch02_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab2 = load("lab2_order_of_operations")
lab4 = load("lab4_ai_applications")


def test_labs_run():
    for name in ("lab1_arithmetic_operations", "lab2_order_of_operations",
                 "lab3_negative_numbers", "lab4_ai_applications"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_parenthesize():
    assert lab2.parenthesize("-3 ** 2") == "(-(3 ** 2))"
    assert lab2.parenthesize("2 ** 3 ** 2") == "(2 ** (3 ** 2))"
    assert lab2.parenthesize("24 / 4 * 2") == "((24 / 4) * 2)"


def test_softmax_stable():
    p = lab4.softmax([1000, 1001])
    assert abs(p.sum() - 1) < 1e-12
    assert abs(p[1] - 0.7310585786) < 1e-9


def test_l1_matches_divmod():
    for a in range(-40, 41):
        for b in range(1, 8):
            assert s.l1_quotient_remainder(a, b) == divmod(a, b)


def test_l2_matches_fmod():
    for a in range(-20, 21):
        for b in (-5, -3, 3, 5):
            assert s.l2_c_style_remainder(a, b) == int(math.fmod(a, b))


def test_l3_l4():
    assert abs(s.l3_log_sum_exp([1000, 1001]) - 1001.3132616875182) < 1e-9
    assert abs(sum(math.exp(v) for v in s.l4_log_softmax([1, 2, 3])) - 1) < 1e-12


def test_l5_kahan():
    xs = [0.1] * 1_000_000
    plain = 0.0
    for v in xs:
        plain += v
    assert abs(s.l5_kahan_sum(xs) - 100000.0) < 1e-9
    assert abs(plain - 100000.0) > 1e-9        # a plain loop drifts


def test_l6_to_base():
    random.seed(0)
    for n in [0, 1, 255] + [random.randrange(10**6) for _ in range(50)]:
        assert s.l6_to_base(n, 2) == bin(n)[2:]
        assert s.l6_to_base(n, 8) == oct(n)[2:]
        assert s.l6_to_base(n, 16) == hex(n)[2:]
