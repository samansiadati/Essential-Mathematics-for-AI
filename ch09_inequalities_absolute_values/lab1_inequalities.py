"""Chapter 9, Lab 1: Properties of inequalities, half-planes, linear programs.

Run:  python lab1_inequalities.py
"""
from fractions import Fraction
from itertools import combinations
import operator

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def satisfies(point, constraints):
    """True if the point satisfies every constraint (a, b, c, op) meaning
    a x + b y  op  c."""
    x, y = point
    return all(OPS[op](a * x + b * y, c) for a, b, c, op in constraints)


def solve_2x2(l1, l2):
    """Intersection of the lines a x + b y = c, or None if parallel."""
    (a1, b1, c1), (a2, b2, c2) = l1, l2
    det = Fraction(a1) * b2 - Fraction(a2) * b1
    if det == 0:
        return None
    return ((c1 * Fraction(b2) - c2 * Fraction(b1)) / det,
            (a1 * Fraction(c2) - a2 * Fraction(c1)) / det)


def feasible_vertices(constraints):
    """Corner points of the region a x + b y <= c (all constraints given as
    <=): intersect every pair of boundary lines and keep the feasible ones."""
    lines = [(a, b, c) for a, b, c in constraints]
    pts = set()
    for l1, l2 in combinations(lines, 2):
        p = solve_2x2(l1, l2)
        if p is not None and all(a * p[0] + b * p[1] <= c for a, b, c in lines):
            pts.add(p)
    return sorted(pts)


def maximize(objective, constraints):
    """Maximize p*x + q*y over the region; the maximum of a linear function is
    attained at a vertex."""
    p, q = objective
    best = max(((p * x + q * y, (x, y)) for x, y in feasible_vertices(constraints)))
    return best


def main():
    print("=== Rules for inequalities: what is NOT allowed ===")
    a, b = -3, 2
    print("-3 < 2 but squares:", a ** 2, "<", b ** 2, "->", a ** 2 < b ** 2, "(squaring can reverse it)")
    a, b = 2, 5
    print("0 < 2 < 5 and reciprocals:", 1 / a, ">", 1 / b, "->", 1 / a > 1 / b, "(reciprocals reverse it)")
    print("multiplying by -1:", 2 < 5, "->", -2 < -5)

    print("\n=== Half-planes: y < 2x + 1 as 2x - y > -1 ===")
    region = [(2, -1, -1, ">")]
    for p in ((0, 0), (1, 2), (1, 3), (1, 4), (0, 3)):
        print(p, "satisfies y < 2x + 1:", satisfies(p, region))
    print("on the line (1, 3) satisfies y <= 2x + 1:", satisfies((1, 3), [(2, -1, -1, ">=")]))

    print("\n=== A system: x + y <= 5, x >= 0, y >= 0 ===")
    system = [(1, 1, 5, "<="), (1, 0, 0, ">="), (0, 1, 0, ">=")]
    for p in ((1, 1), (3, 3), (-1, 2), (5, 0)):
        print(p, "->", satisfies(p, system))

    print("\n=== Linear program: maximize 3a + 4b ===")
    cons = [(1, 1, 5), (2, 3, 12), (-1, 0, 0), (0, -1, 0)]     # all as <=
    verts = feasible_vertices(cons)
    print("vertices:", [(str(x), str(y)) for x, y in verts])
    for x, y in verts:
        print(f"  ({x}, {y}) -> {3 * x + 4 * y}")
    value, (x, y) = maximize((3, 4), cons)
    print("maximum", value, "at", (str(x), str(y)))


if __name__ == "__main__":
    main()
