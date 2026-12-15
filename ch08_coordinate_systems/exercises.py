"""Chapter 8: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_minkowski(p, q, order):
    """L1: Minkowski distance between two points of ANY dimension. order=1 is
    Manhattan, order=2 Euclidean, order=math.inf Chebyshev (the largest
    coordinate difference). Example: (1, 2), (4, 6) -> 7, 5, 4."""
    raise NotImplementedError


def l2_line_through(p1, p2):
    """L2: the line A x + B y = C through two points, as integers (A, B, C)
    with no common factor and A > 0 (or A == 0 and B > 0). Raise ValueError
    if the points coincide. A vertical line must work: (2,1), (2,5) ->
    (1, 0, 2). Use fractions.Fraction for exactness."""
    raise NotImplementedError


def l3_point_line_distance(A, B, C, p):
    """L3: distance from point p to the line A x + B y = C and the foot of
    the perpendicular, as (distance, (x_foot, y_foot)).
    Example: (1, 2, 4, (3, 2)) -> (3/sqrt(5), (2.4, 0.8))."""
    raise NotImplementedError


def l4_iou(a, b):
    """L4: intersection over union of two boxes (x_min, y_min, x_max, y_max).
    Boxes that do not overlap give 0.0; if both boxes have zero area return
    0.0 instead of dividing by zero. Example: (0,0,4,4), (2,2,6,6) -> 1/7."""
    raise NotImplementedError


def l5_to_polar(x, y):
    """L5a: (x, y) -> (r, theta) with theta in (-pi, pi]. Use atan2: show
    that atan(y/x) gives the wrong angle for (-1, -1)."""
    raise NotImplementedError


def l5_to_cartesian(r, theta):
    """L5b: (r, theta) -> (x, y). Round trips must reproduce the point."""
    raise NotImplementedError


def l6_signed_area(points):
    """L6 (challenge): signed area of a polygon from its vertices in order,
    by the shoelace formula: positive if the vertices run counterclockwise,
    negative if clockwise. The ordinary area is the absolute value.
    Example: the rectangle (0,0),(4,0),(4,3),(0,3) -> 12."""
    raise NotImplementedError
