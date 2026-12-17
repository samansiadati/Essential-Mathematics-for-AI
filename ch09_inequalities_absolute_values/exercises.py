"""Chapter 9: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_in_region(point, constraints):
    """L1: True if the point satisfies EVERY constraint. A constraint is a
    tuple (a, b, c, op) meaning  a*x + b*y  op  c  with op one of
    "<", "<=", ">", ">=". Example: the constraints
    [(1, 1, 5, "<="), (1, 0, 0, ">="), (0, 1, 0, ">=")] describe the triangle
    x + y <= 5, x >= 0, y >= 0."""
    raise NotImplementedError


def l2_solve_abs_equation(a, b, c):
    """L2: all solutions of |a*x + b| = c as a sorted list of fractions.Fraction.
    Return [] if there is none, and the string "all real numbers" if a == 0
    and |b| == c. Remember: an absolute value is never negative, and
    c == 0 gives exactly one solution."""
    raise NotImplementedError


def l3_within_tolerance(x, target, rel=0.0, abs_tol=0.0):
    """L3: True if |x - target| <= max(rel * max(|x|, |target|), abs_tol),
    the rule used by math.isclose. Check against math.isclose on random
    numbers, and show why abs_tol is needed when the target is 0."""
    raise NotImplementedError


def l4_soft_threshold(z, lam):
    """L4: the minimizer of 0.5 * (w - z)**2 + lam * |w| over w, which is
    sign(z) * max(|z| - lam, 0). Work for numbers and NumPy arrays, and
    check it against a grid search. Why is the result exactly 0 for
    |z| <= lam?"""
    raise NotImplementedError


def l5_huber(e, delta=1.0):
    """L5: the Huber loss: 0.5*e**2 if |e| <= delta, otherwise
    delta*(|e| - 0.5*delta). Work for numbers and NumPy arrays. Check that
    the two pieces agree at |e| = delta."""
    raise NotImplementedError


def l6_solve_abs_inequality(a, b, c, op):
    """L6 (challenge): solve |a*x + b|  op  c  for op in "<", "<=", ">", ">=".
    Return a list of disjoint intervals (low, high, low_closed, high_closed),
    sorted, using math.inf for unbounded ends and Fractions for finite ends.
    [] means no solution; all real numbers is [(-inf, inf, False, False)].
    Handle c <= 0, a == 0, and a < 0 (which reverses the order of the ends)."""
    raise NotImplementedError
