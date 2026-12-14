"""Chapter 7: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_is_identity(f, g, trials=200, lo=-10.0, hi=10.0, tol=1e-9, seed=0):
    """L1: test numerically whether f(x) == g(x) for random x in [lo, hi].
    Skip points where either function raises ZeroDivisionError, ValueError or
    OverflowError (they are outside the common domain). Return False as soon
    as the functions differ; return True only if at least one point was
    tested and all agreed. Explain in a comment why True is not a proof."""
    raise NotImplementedError


def l2_valid_solutions(residual, candidates, tol=1e-9):
    """L2: keep only the candidates that satisfy the ORIGINAL equation.
    residual(x) = (left side) - (right side). A candidate for which the
    residual cannot be computed (ZeroDivisionError, ValueError) is invalid.
    Example: sqrt(x + 2) = x has candidates [-1, 2] after squaring, and only
    2 is valid."""
    raise NotImplementedError


def l3_solve_linear_inequality(a, b, c, op):
    """L3: solve a*x + b  op  c  for op in {"<", "<=", ">", ">="}.
    Return (low, high, low_closed, high_closed) using +-math.inf for
    unbounded sides, or "all real numbers" / "no solution" if a == 0.
    Remember that dividing by a negative number flips the inequality.
    Example: (-2, 0, 6, ">") -> (-inf, -3.0, False, False)."""
    raise NotImplementedError


def l4_least_squares_slope(xs, ys):
    """L4: the slope w minimizing sum (y - w x)^2, found by completing the
    square, and the minimum loss. Return (w, min_loss) with
    w = sum(xy)/sum(x^2) and min_loss = sum(y^2) - sum(xy)^2/sum(x^2)."""
    raise NotImplementedError


def l5_squared_distances(A, B):
    """L5: matrix D with D[i][j] = squared distance between row i of A and
    row j of B, computed with |a|^2 - 2 a.b + |b|^2 and NumPy (no Python
    loops). Clip tiny negative values (rounding) to 0."""
    raise NotImplementedError


def l6_variance_welford(xs):
    """L6 (challenge): population variance in one pass with Welford's
    algorithm: for each x update n, delta = x - mean, mean += delta / n,
    m2 += delta * (x - mean); the variance is m2 / n. Show that it gives
    22.5 for 1e9 + [4, 7, 13, 16] while mean(x^2) - mean(x)^2 does not."""
    raise NotImplementedError
