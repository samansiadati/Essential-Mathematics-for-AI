"""Chapter 9, Lab 2: Absolute values, tolerances, and distance.

Run:  python lab2_absolute_values.py
"""
import math
import random
from fractions import Fraction
import numpy as np

INF = math.inf


def solve_abs_equation(a, b, c):
    """Solutions of |a x + b| = c (exact, as Fractions), sorted."""
    a, b, c = Fraction(a), Fraction(b), Fraction(c)
    if c < 0:
        return []                               # an absolute value is never negative
    if a == 0:
        return "all real numbers" if abs(b) == c else []
    return sorted({(c - b) / a, (-c - b) / a})  # a x + b = c  or  a x + b = -c


def abs_ball(center, radius, strict=True):
    """Solution set of |x - center| < radius (or <=) as one interval."""
    if radius < 0 or (radius == 0 and strict):
        return None
    return (center - radius, center + radius, not strict, not strict)


def within_tolerance(x, target, rel=0.0, abs_tol=0.0):
    """|x - target| <= max(rel * max(|x|, |target|), abs_tol), the rule used by
    math.isclose."""
    return abs(x - target) <= max(rel * max(abs(x), abs(target)), abs_tol)


def main():
    print("=== Absolute value equations |a x + b| = c ===")
    print("|x| = 4        :", solve_abs_equation(1, 0, 4))
    print("|x - 2| = 3    :", solve_abs_equation(1, -2, 3))
    print("|2x + 1| = 0   :", solve_abs_equation(2, 1, 0))
    print("|x + 3| = -2   :", solve_abs_equation(1, 3, -2))

    print("\n=== Inequalities |x - a| < r : within r of a ===")
    print("|x - 2| < 3  ->", abs_ball(2, 3))
    print("|x - 2| <= 3 ->", abs_ball(2, 3, strict=False))
    print("point 4.5 within 3 of 2:", abs(4.5 - 2) < 3, "| point 6:", abs(6 - 2) < 3)

    print("\n=== Properties, checked at random points ===")
    rng = random.Random(0)
    pairs = [(rng.uniform(-9, 9), rng.uniform(-9, 9)) for _ in range(1000)]
    print("|ab| = |a||b|           :", all(math.isclose(abs(a * b), abs(a) * abs(b)) for a, b in pairs))
    print("|a+b| <= |a| + |b|      :", all(abs(a + b) <= abs(a) + abs(b) + 1e-12 for a, b in pairs))
    print("| |a| - |b| | <= |a-b|  :", all(abs(abs(a) - abs(b)) <= abs(a - b) + 1e-12 for a, b in pairs))
    print("equality example: |3 + 4| =", abs(3 + 4), "= |3| + |4| ; |3 + (-4)| =", abs(3 - 4), "< 7")

    print("\n=== Cauchy-Schwarz: |a.b| <= |a| |b| ===")
    A, B = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    print("a.b =", A @ B, "| |a||b| =", round(np.linalg.norm(A) * np.linalg.norm(B), 4))
    vecs = [(np.array([rng.gauss(0, 1) for _ in range(5)]), np.array([rng.gauss(0, 1) for _ in range(5)]))
            for _ in range(200)]
    ok = all(abs(u @ v) <= np.linalg.norm(u) * np.linalg.norm(v) + 1e-12 for u, v in vecs)
    print("holds for 200 random pairs in 5 dimensions:", ok)
    print("so the cosine a.b/(|a||b|) always lies in [-1, 1]:", round(float(A @ B / (np.linalg.norm(A) * np.linalg.norm(B))), 4))

    print("\n=== Tolerance: what 'close' means ===")
    print("math.isclose(1, 2, rel_tol=0.6)       :", math.isclose(1, 2, rel_tol=0.6))
    print("np.isclose(1, 2, rtol=0.6, atol=0)    :", np.isclose(1, 2, rtol=0.6, atol=0))
    print("np.isclose(2, 1, rtol=0.6, atol=0)    :", np.isclose(2, 1, rtol=0.6, atol=0), " <- not symmetric")
    print("0.1 + 0.2 vs 0.3, rel 1e-9            :", within_tolerance(0.1 + 0.2, 0.3, rel=1e-9))
    print("1e-12 vs 0, relative only             :", within_tolerance(1e-12, 0.0, rel=1e-9))
    print("1e-12 vs 0, with abs_tol 1e-9         :", within_tolerance(1e-12, 0.0, rel=1e-9, abs_tol=1e-9))


if __name__ == "__main__":
    main()
