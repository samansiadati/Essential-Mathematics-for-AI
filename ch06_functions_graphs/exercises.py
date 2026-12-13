"""Chapter 6: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_compose(*fs):
    """L1: return the function x -> f1(f2(...fn(x))): the rightmost function
    acts first. Example: l1_compose(f, g)(2) with f = 2x+1, g = x^2 is 9."""
    raise NotImplementedError


def l2_is_function(pairs):
    """L2: True if the relation, given as a collection of (x, y) pairs, is a
    function (every x has exactly one y). Repeating the same pair is fine."""
    raise NotImplementedError


def l3_average_rate(f, a, b):
    """L3a: slope of the secant line of f between x = a and x = b."""
    raise NotImplementedError


def l3_slope_at(f, x, h=1e-6):
    """L3b: slope of f at x, estimated with the symmetric interval
    [x - h, x + h]. Check that it gives about 2 for f(x) = x^2 at x = 1."""
    raise NotImplementedError


def l4_numeric_inverse(f, y, lo, hi, tol=1e-12):
    """L4: find x in [lo, hi] with f(x) = y for an increasing function f,
    using bisection (halve the interval until it is shorter than tol).
    Raise ValueError if y is not between f(lo) and f(hi). Test it by
    inverting the sigmoid: the result should be the logit."""
    raise NotImplementedError


def l5_softmax_temperature(logits, T=1.0):
    """L5: softmax of logits / T, computed stably (subtract the maximum).
    Return a list of probabilities. T must be positive."""
    raise NotImplementedError


def l6_transform(f, a=1.0, b=1.0, h=0.0, k=0.0):
    """L6 (challenge): return the function g(x) = a * f(b * (x - h)) + k.
    Use it to build a parabola with vertex (h, k) from f(x) = x^2, and show
    that the vertex of a*(x-h)^2 + k is (h, k)."""
    raise NotImplementedError
