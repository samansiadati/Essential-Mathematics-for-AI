"""Chapter 8: solutions to the coding exercises (L1-L6)."""
import math
from fractions import Fraction


def l1_minkowski(p, q, order):
    diffs = [abs(a - b) for a, b in zip(p, q)]
    if order == math.inf:
        return max(diffs)
    return sum(d ** order for d in diffs) ** (1 / order)


def l2_line_through(p1, p2):
    (x1, y1), (x2, y2) = [(Fraction(a), Fraction(b)) for a, b in (p1, p2)]
    if (x1, y1) == (x2, y2):
        raise ValueError("the two points coincide")
    A, B = y2 - y1, x1 - x2          # (A, B) is perpendicular to the line
    C = A * x1 + B * y1
    scale = math.lcm(A.denominator, B.denominator, C.denominator)
    A, B, C = int(A * scale), int(B * scale), int(C * scale)
    g = math.gcd(math.gcd(abs(A), abs(B)), abs(C)) or 1
    A, B, C = A // g, B // g, C // g
    if A < 0 or (A == 0 and B < 0):
        A, B, C = -A, -B, -C
    return A, B, C


def l3_point_line_distance(A, B, C, p):
    x0, y0 = p
    value = A * x0 + B * y0 - C                     # zero exactly on the line
    dist = abs(value) / math.hypot(A, B)
    k = value / (A * A + B * B)
    return dist, (x0 - k * A, y0 - k * B)            # step back along (A, B)


def l4_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def l5_to_polar(x, y):
    return math.hypot(x, y), math.atan2(y, x)


def l5_to_cartesian(r, theta):
    return r * math.cos(theta), r * math.sin(theta)


def l6_signed_area(points):
    s = 0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1           # twice the signed area of a triangle
    return s / 2


if __name__ == "__main__":
    print(l1_minkowski((1, 2), (4, 6), 1), l1_minkowski((1, 2), (4, 6), math.inf))
    print(l2_line_through((2, 1), (2, 5)), l2_line_through((1, 2), (4, 6)))
    print(l3_point_line_distance(1, 2, 4, (3, 2)))
    print(l4_iou((0, 0, 4, 4), (2, 2, 6, 6)))
    print(l5_to_polar(-1, -1))
    print(l6_signed_area([(0, 0), (4, 0), (4, 3), (0, 3)]))
