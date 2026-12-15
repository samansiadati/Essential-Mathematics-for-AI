"""Chapter 8, Lab 2: Lines, circles, and areas from coordinates.

Run:  python lab2_lines_circles.py
"""
import math
from fractions import Fraction


def line_through(p1, p2):
    """Line A x + B y = C through two points, with integer-like, normalized
    coefficients (A >= 0, common factors removed)."""
    (x1, y1), (x2, y2) = [(Fraction(a), Fraction(b)) for a, b in (p1, p2)]
    if (x1, y1) == (x2, y2):
        raise ValueError("the two points coincide")
    A, B = y2 - y1, x1 - x2                      # normal vector
    C = A * x1 + B * y1
    scale = math.lcm(A.denominator, B.denominator, C.denominator)
    A, B, C = int(A * scale), int(B * scale), int(C * scale)
    g = math.gcd(math.gcd(abs(A), abs(B)), abs(C)) or 1
    A, B, C = A // g, B // g, C // g
    if A < 0 or (A == 0 and B < 0):
        A, B, C = -A, -B, -C
    return A, B, C


def slope(p1, p2):
    (x1, y1), (x2, y2) = p1, p2
    return None if x1 == x2 else Fraction(y2 - y1) / Fraction(x2 - x1)


def are_parallel(m1, m2):
    return m1 == m2                               # None == None: both vertical


def are_perpendicular(m1, m2):
    if m1 is None:
        return m2 == 0
    if m2 is None:
        return m1 == 0
    return m1 * m2 == -1


def point_line_distance(A, B, C, p):
    """Distance from p to the line A x + B y = C, and the foot of the
    perpendicular."""
    x0, y0 = p
    value = A * x0 + B * y0 - C
    dist = abs(value) / math.hypot(A, B)
    k = value / (A * A + B * B)
    return dist, (x0 - k * A, y0 - k * B)


def intersect(l1, l2):
    """Intersection of two lines (A, B, C), or None if parallel."""
    (a1, b1, c1), (a2, b2, c2) = l1, l2
    det = a1 * b2 - a2 * b1
    if det == 0:
        return None
    return (Fraction(c1 * b2 - c2 * b1, det), Fraction(a1 * c2 - a2 * c1, det))


def circle_from_general(D, E, F):
    """x^2 + y^2 + D x + E y + F = 0 -> (h, k, r) by completing the square,
    or None if it is not a real circle."""
    h, k = -D / 2, -E / 2
    r2 = h * h + k * k - F
    return (h, k, math.sqrt(r2)) if r2 > 0 else None


def line_circle_intersections(m, b, h, k, r):
    """Intersections of y = m x + b with the circle (x-h)^2 + (y-k)^2 = r^2."""
    A = 1 + m * m
    B = 2 * (m * (b - k) - h)
    C = h * h + (b - k) ** 2 - r * r
    disc = B * B - 4 * A * C
    if disc < 0:
        return []
    xs = {(-B + s * math.sqrt(disc)) / (2 * A) for s in (1, -1)}
    return sorted((x, m * x + b) for x in xs)


def shoelace_area(points):
    """Area of a polygon from its vertices (in order)."""
    s = 0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def main():
    print("=== A line from two points ===")
    print("through (1,2) and (4,6):", line_through((1, 2), (4, 6)), "  slope", slope((1, 2), (4, 6)))
    print("through (3,4) and (4,6) [y = 2x - 2]:", line_through((3, 4), (4, 6)))
    print("vertical line through (2,1), (2,5):", line_through((2, 1), (2, 5)), "  slope", slope((2, 1), (2, 5)))

    print("\n=== Parallel and perpendicular ===")
    print("slopes 2 and 2     parallel      :", are_parallel(2, 2))
    print("slopes 2 and -1/2  perpendicular :", are_perpendicular(2, Fraction(-1, 2)))
    print("horizontal (0) and vertical (None):", are_perpendicular(0, None))

    print("\n=== Distance from a point to a line ===")
    d, foot = point_line_distance(1, 2, 4, (3, 2))          # line x + 2y = 4
    print("distance:", round(d, 4), "= 3/sqrt(5) =", round(3 / math.sqrt(5), 4), "| foot:", foot)

    print("\n=== Intersections ===")
    print("y = 2x + 1 and y = -x + 4:", intersect((2, -1, -1), (1, 1, 4)))
    print("parallel lines:", intersect((1, 2, 3), (2, 4, 7)))
    print("x^2 + y^2 = 25 and y = x + 1:", line_circle_intersections(1, 1, 0, 0, 5))
    print("line missing the circle      :", line_circle_intersections(0, 9, 0, 0, 5))

    print("\n=== Circles ===")
    print("x^2 + y^2 - 4x + 6y - 12 = 0 ->", circle_from_general(-4, 6, -12))
    print("x^2 + y^2 + 1 = 0 (no real circle) ->", circle_from_general(0, 0, 1))

    print("\n=== Areas from coordinates (shoelace) ===")
    print("triangle (0,0),(4,0),(0,3)      :", shoelace_area([(0, 0), (4, 0), (0, 3)]))
    print("rectangle 4 x 3                 :", shoelace_area([(0, 0), (4, 0), (4, 3), (0, 3)]))
    print("L-shaped polygon                :", shoelace_area([(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)]))
    print("three collinear points (area 0) :", shoelace_area([(0, 0), (1, 1), (2, 2)]))


if __name__ == "__main__":
    main()
