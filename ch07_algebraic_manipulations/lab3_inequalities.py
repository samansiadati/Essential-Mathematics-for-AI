"""Chapter 7, Lab 3: Inequalities, intervals, and feasible regions.

Run:  python lab3_inequalities.py
"""
import math
import numpy as np
import sympy as sp

INF = math.inf


def solve_linear_inequality(a, b, c, op):
    """Solve a x + b  op  c  for op in {"<", "<=", ">", ">="}.
    Returns (low, high, low_closed, high_closed), or the strings
    "all real numbers" / "no solution" when the variable cancels."""
    rhs = c - b
    if a == 0:
        holds = {"<": 0 < rhs, "<=": 0 <= rhs, ">": 0 > rhs, ">=": 0 >= rhs}[op]
        return "all real numbers" if holds else "no solution"
    bound = rhs / a
    if a < 0:                                   # dividing by a negative flips it
        op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]
    closed = "=" in op
    if op.startswith("<"):
        return (-INF, bound, False, closed)
    return (bound, INF, closed, False)


def in_interval(x, interval):
    low, high, low_closed, high_closed = interval
    above = x > low or (low_closed and x == low)
    below = x < high or (high_closed and x == high)
    return above and below


def sign_chart(f, critical_points):
    """Sign of f between consecutive critical points (test one point each)."""
    pts = sorted(critical_points)
    tests = [pts[0] - 1] + [(p + q) / 2 for p, q in zip(pts, pts[1:])] + [pts[-1] + 1]
    return [(t, "+" if f(t) > 0 else "-") for t in tests]


def main():
    print("=== Linear inequalities ===")
    print("5x - 4 <= 16 :", solve_linear_inequality(5, -4, 16, "<="))
    print("-2x > 6      :", solve_linear_inequality(-2, 0, 6, ">"), " (the sign flipped)")
    print("0x + 1 < 5   :", solve_linear_inequality(0, 1, 5, "<"))
    print("0x + 9 < 5   :", solve_linear_inequality(0, 9, 5, "<"))
    iv = solve_linear_inequality(0.8, -4, 0, ">")
    print("score 0.8x - 4 > 0 (logistic boundary):", iv, "| x = 6 inside:", in_interval(6, iv))

    print("\n=== Compound and quadratic inequalities with SymPy ===")
    x = sp.symbols("x")
    solve = lambda rel: sp.solve_univariate_inequality(rel, x, relational=False)
    both = sp.Intersection(solve(-1 < 2 * x + 3), solve(2 * x + 3 <= 7))
    print("-1 < 2x + 3 <= 7  :", both)
    print("x^2 - x - 6 > 0   :", solve(x ** 2 - x - 6 > 0))
    print("x^2 - 5x + 6 <= 0 :", solve(x ** 2 - 5 * x + 6 <= 0))
    print("(x-1)/(x+2) >= 0  :", solve((x - 1) / (x + 2) >= 0))

    print("\n=== A sign chart by testing points ===")
    f = lambda t: t ** 2 - t - 6                  # (x-3)(x+2)
    for t, s in sign_chart(f, [-2, 3]):
        print(f"  test x = {t:>5}: f = {f(t):>6.2f}  sign {s}")

    print("\n=== Feasible region: x + y <= 5, x >= 0, y >= 0 ===")
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 6, size=(100_000, 2))
    inside = (pts[:, 0] + pts[:, 1] <= 5)
    area = inside.mean() * 36
    print("estimated area:", round(area, 2), "(exact 12.5)")
    best = max(((3 * a + 2 * b, (a, b)) for a, b in [(0, 0), (5, 0), (0, 5)]))
    print("maximum of 3a + 2b over the vertices:", best)

    print("\n=== SVM-style margin constraints y (w.x + b) >= 1 ===")
    w, b = np.array([1.0, 1.0]), -3.0
    data = [((3, 2), +1), ((1, 1), -1), ((2, 1.5), +1)]
    for xi, yi in data:
        margin = yi * (w @ np.array(xi) + b)
        print(f"point {xi}, label {yi:+d}: y(w.x+b) = {margin:.2f}",
              "OK" if margin >= 1 else "violates the margin")


if __name__ == "__main__":
    main()
