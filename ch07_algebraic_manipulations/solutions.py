"""Chapter 7: solutions to the coding exercises (L1-L6)."""
import math
import random
import numpy as np


def l1_is_identity(f, g, trials=200, lo=-10.0, hi=10.0, tol=1e-9, seed=0):
    rng = random.Random(seed)
    tested = 0
    for _ in range(trials):
        x = rng.uniform(lo, hi)
        try:
            a, b = f(x), g(x)
        except (ZeroDivisionError, ValueError, OverflowError):
            continue                       # outside the common domain
        tested += 1
        if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
            return False                   # one counterexample disproves it
    # Agreement at finitely many points is evidence, not a proof: two
    # different functions can coincide at every point we happened to test.
    return tested > 0


def l2_valid_solutions(residual, candidates, tol=1e-9):
    good = []
    for c in candidates:
        try:
            if abs(residual(c)) < tol:
                good.append(c)
        except (ZeroDivisionError, ValueError):
            pass
    return good


def l3_solve_linear_inequality(a, b, c, op):
    rhs = c - b
    if a == 0:
        holds = {"<": 0 < rhs, "<=": 0 <= rhs, ">": 0 > rhs, ">=": 0 >= rhs}[op]
        return "all real numbers" if holds else "no solution"
    bound = rhs / a
    if a < 0:
        op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]
    closed = "=" in op
    if op.startswith("<"):
        return (-math.inf, bound, False, closed)
    return (bound, math.inf, closed, False)


def l4_least_squares_slope(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    sxy, sxx, syy = (xs * ys).sum(), (xs ** 2).sum(), (ys ** 2).sum()
    # L(w) = sxx w^2 - 2 sxy w + syy = sxx (w - sxy/sxx)^2 + syy - sxy^2/sxx
    return float(sxy / sxx), float(syy - sxy ** 2 / sxx)


def l5_squared_distances(A, B):
    A, B = np.asarray(A, float), np.asarray(B, float)
    d2 = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)[None, :]
    return np.maximum(d2, 0.0)


def l6_variance_welford(xs):
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return m2 / n


if __name__ == "__main__":
    print(l1_is_identity(lambda t: (t + 3) * (t - 5), lambda t: t * t - 2 * t - 15))
    print(l2_valid_solutions(lambda t: math.sqrt(t + 2) - t, [-1.0, 2.0]))
    print(l3_solve_linear_inequality(-2, 0, 6, ">"))
    print(l4_least_squares_slope([1, 2, 3], [2, 4, 5]))
    print(l5_squared_distances([[1, 2]], [[4, 6]]))
    print(l6_variance_welford([1e9 + v for v in (4, 7, 13, 16)]))
