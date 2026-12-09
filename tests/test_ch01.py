"""Smoke tests: every Chapter 1 lab runs, and the solutions are correct."""
import itertools
import pathlib
import runpy
import sys

CH = pathlib.Path(__file__).resolve().parents[1] / "ch01_numbers_sets_logic"
sys.path.insert(0, str(CH))

import solutions as s  # noqa: E402
import lab2_sets  # noqa: E402


def test_labs_run():
    for name in ("lab1_floating_point", "lab2_sets",
                 "lab3_logic_neuron", "lab4_preprocessing"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")


def test_jaccard_and_power_set():
    assert lab2_sets.jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert len(lab2_sets.power_set({1, 2, 3})) == 8


def test_l1_l2():
    big, tiny = s.l1_float32_limits()
    assert big > 3.4e38 and tiny < 1.2e-38
    assert s.l2_is_subset({1, 2}, {1, 2, 3})
    assert not s.l2_is_subset({1, 4}, {1, 2, 3})


def test_l3_contrapositive():
    imp = s.l3_truth_table(lambda p, q: (not p) or q, 2)
    contra = s.l3_truth_table(lambda p, q: q or (not p), 2)
    assert imp == contra


def test_l4_adder():
    for x, y in itertools.product(range(0, 256, 5), repeat=2):
        assert s.l4_add_8bit(x, y) == (x + y) % 256


def test_l5_and_l6():
    assert s.l5_precision_recall(set(range(8)), set(range(2, 12))) == (0.75, 0.6)
    assert s.l5_precision_recall(set(), {1}) == (0.0, 0.0)
    assert s.l6_first_unrepresentable_successor() == 9007199254740992
