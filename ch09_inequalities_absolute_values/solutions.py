"""Chapter 9: solutions to the coding exercises (L1-L6)."""
import math
import operator
from fractions import Fraction

import numpy as np

_OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
INF = math.inf


def l1_in_region(point, constraints):
    x, y = point
    return all(_OPS[op](a * x + b * y, c) for a, b, c, op in constraints)


def l2_solve_abs_equation(a, b, c):
    a, b, c = Fraction(a), Fraction(b), Fraction(c)
    if c < 0:
        return []                               # |anything| >= 0 > c
    if a == 0:
        return "all real numbers" if abs(b) == c else []
    return sorted({(c - b) / a, (-c - b) / a})   # a x + b = c  or  a x + b = -c


def l3_within_tolerance(x, target, rel=0.0, abs_tol=0.0):
    return abs(x - target) <= max(rel * max(abs(x), abs(target)), abs_tol)


def l4_soft_threshold(z, lam):
    z = np.asarray(z, float)
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0) + 0.0
    # For |z| <= lam both w > 0 and w < 0 make the objective larger than w = 0:
    # the penalty lam |w| grows faster than the quadratic can pay back.


def l5_huber(e, delta=1.0):
    e = np.asarray(e, float)
    return np.where(np.abs(e) <= delta, 0.5 * e ** 2, delta * (np.abs(e) - 0.5 * delta))


def l6_solve_abs_inequality(a, b, c, op):
    a, b, c = Fraction(a), Fraction(b), Fraction(c)
    ALL, NONE = [(-INF, INF, False, False)], []
    if a == 0:                                          # a constant statement
        return ALL if _OPS[op](abs(b), c) else NONE
    # Step 1: the solution set for u = a x + b, as intervals in u.
    if op == "<":
        u = NONE if c <= 0 else [(-c, c, False, False)]
    elif op == "<=":
        u = NONE if c < 0 else [(-c, c, True, True)]
    elif op == ">":
        if c < 0:
            u = ALL
        elif c == 0:
            u = [(-INF, Fraction(0), False, False), (Fraction(0), INF, False, False)]
        else:
            u = [(-INF, -c, False, False), (c, INF, False, False)]
    else:                                               # ">="
        u = ALL if c <= 0 else [(-INF, -c, False, True), (c, INF, True, False)]
    # Step 2: x = (u - b) / a; a negative a reverses the order of the ends.
    def to_x(v, flip):
        if v in (INF, -INF):
            return -v if flip else v
        return (v - b) / a

    out = []
    for lo, hi, lc, hc in u:
        if a > 0:
            out.append((to_x(lo, False), to_x(hi, False), lc, hc))
        else:
            out.append((to_x(hi, True), to_x(lo, True), hc, lc))
    return sorted(out, key=lambda iv: iv[0])


if __name__ == "__main__":
    print(l1_in_region((1, 1), [(1, 1, 5, "<="), (1, 0, 0, ">="), (0, 1, 0, ">=")]))
    print(l2_solve_abs_equation(1, -2, 3), l2_solve_abs_equation(1, 3, -2))
    print(l3_within_tolerance(1e-12, 0.0, rel=1e-9, abs_tol=1e-9))
    print(l4_soft_threshold([-2.5, -0.5, 3.0], 1.0))
    print(l5_huber([0.5, 3.0]))
    print(l6_solve_abs_inequality(1, -2, 3, "<"), l6_solve_abs_inequality(-2, 1, 3, ">="))
