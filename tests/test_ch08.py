"""Smoke tests: every Chapter 8 lab runs, and the solutions are correct."""
import importlib.util
import math
import pathlib
import runpy
import random

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

CH = pathlib.Path(__file__).resolve().parents[1] / "ch08_coordinate_systems"


def load(name):
    """Load a module from this chapter folder under a unique name."""
    spec = importlib.util.spec_from_file_location(f"ch08_{name}", CH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load("solutions")
lab1 = load("lab1_points_distances")
lab2 = load("lab2_lines_circles")
lab3 = load("lab3_polar_images_boxes")
lab4 = load("lab4_geometry_in_ai")


def test_labs_run(tmp_path):
    for name in ("lab2_lines_circles", "lab3_polar_images_boxes",
                 "lab4_geometry_in_ai"):
        runpy.run_path(str(CH / f"{name}.py"), run_name="__main__")
    lab1.main()
    lab1.plot_unit_balls(tmp_path)
    assert (tmp_path / "unit_balls.png").exists()


def test_l1_minkowski():
    assert s.l1_minkowski((1, 2), (4, 6), 1) == 7
    assert s.l1_minkowski((1, 2), (4, 6), 2) == 5
    assert s.l1_minkowski((1, 2), (4, 6), math.inf) == 4
    assert math.isclose(s.l1_minkowski((1, 2, 3), (4, 6, 3), 2), 5)
    rng = random.Random(0)
    for _ in range(100):                          # triangle inequality
        a, b, c = [tuple(rng.uniform(-5, 5) for _ in range(4)) for _ in range(3)]
        for order in (1, 2, math.inf):
            assert s.l1_minkowski(a, c, order) <= \
                s.l1_minkowski(a, b, order) + s.l1_minkowski(b, c, order) + 1e-9
    assert math.isclose(s.l1_minkowski((1, 2), (4, 6), 2), lab1.minkowski((1, 2), (4, 6), 2))


def test_l2_line_through():
    assert s.l2_line_through((2, 1), (2, 5)) == (1, 0, 2)           # vertical
    assert s.l2_line_through((0, 3), (5, 3)) == (0, 1, 3)           # horizontal
    assert s.l2_line_through((3, 4), (4, 6)) == (2, -1, 2)          # y = 2x - 2
    assert s.l2_line_through((1, 2), (4, 6)) == (4, -3, -2)
    assert s.l2_line_through((4, 6), (1, 2)) == (4, -3, -2)         # order irrelevant
    with pytest.raises(ValueError):
        s.l2_line_through((1, 1), (1, 1))
    for p1, p2 in (((0, 0), (3, 7)), ((-2, 5), (4, -1)), ((0.5, 1), (2.5, 4))):
        A, B, C = s.l2_line_through(p1, p2)
        for p in (p1, p2):
            assert math.isclose(A * p[0] + B * p[1], C)


def test_l3_point_line_distance():
    d, foot = s.l3_point_line_distance(1, 2, 4, (3, 2))
    assert math.isclose(d, 3 / math.sqrt(5)) and np.allclose(foot, (2.4, 0.8))
    assert s.l3_point_line_distance(1, 0, 2, (5, 9))[0] == 3        # vertical line
    d, foot = s.l3_point_line_distance(1, 2, 4, (2, 1))             # on the line
    assert math.isclose(d, 0, abs_tol=1e-12)
    d, foot = s.l3_point_line_distance(3, 4, 12, (0, 0))
    assert math.isclose(d, 12 / 5)
    assert math.isclose(3 * foot[0] + 4 * foot[1], 12)               # foot on the line


def test_l4_iou():
    assert math.isclose(s.l4_iou((0, 0, 4, 4), (2, 2, 6, 6)), 1 / 7)
    assert s.l4_iou((0, 0, 4, 4), (0, 0, 4, 4)) == 1.0
    assert s.l4_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert s.l4_iou((0, 0, 1, 1), (1, 0, 2, 1)) == 0.0                # touching edges
    assert s.l4_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0
    assert math.isclose(s.l4_iou((0, 0, 4, 4), (1, 1, 3, 3)), 4 / 16)  # contained
    assert math.isclose(lab3.iou((0, 0, 4, 4), (2, 2, 6, 6)), 1 / 7)


def test_l5_polar_round_trip():
    for pt in ((3, 4), (-1, -1), (-2, 5), (0, -3), (1, 0), (-4, 0)):
        r, th = s.l5_to_polar(*pt)
        assert -math.pi < th <= math.pi
        assert np.allclose(s.l5_to_cartesian(r, th), pt, atol=1e-12)
    assert math.isclose(s.l5_to_polar(-1, -1)[1], -3 * math.pi / 4)
    assert math.isclose(math.atan(-1 / -1), math.pi / 4)             # why atan fails
    assert math.isclose(s.l5_to_polar(3, 4)[0], 5)


def test_l6_signed_area():
    rect = [(0, 0), (4, 0), (4, 3), (0, 3)]
    assert s.l6_signed_area(rect) == 12
    assert s.l6_signed_area(rect[::-1]) == -12
    lshape = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)]
    assert abs(s.l6_signed_area(lshape)) == 6
    assert s.l6_signed_area([(0, 0), (1, 1), (2, 2)]) == 0
    assert math.isclose(abs(s.l6_signed_area(
        [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 2000, endpoint=False)])),
        math.pi, rel_tol=1e-5)                                        # unit circle
    assert lab2.shoelace_area(lshape) == 6


def test_lab_geometry():
    assert lab2.circle_from_general(-4, 6, -12) == (2.0, -3.0, 5.0)
    assert lab2.circle_from_general(0, 0, 1) is None
    pts = lab2.line_circle_intersections(1, 1, 0, 0, 5)
    assert np.allclose(pts, [(-4, -3), (3, 4)])
    assert lab2.line_circle_intersections(0, 9, 0, 0, 5) == []
    assert lab2.are_perpendicular(0, None)
    assert lab4.nearest((170, 50000), [(180, 50100), (170, 52000)]) == 0
    assert lab4.nearest((170, 50000), [(180, 50100), (170, 52000)], scale=(10, 10000)) == 1
    assert lab4.distance_contrast(2) > lab4.distance_contrast(1000)
