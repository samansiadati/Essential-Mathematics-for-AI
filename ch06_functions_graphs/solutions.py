"""Chapter 6: solutions to the coding exercises (L1-L6)."""
import math


def l1_compose(*fs):
    def composed(x):
        for f in reversed(fs):          # rightmost function acts first
            x = f(x)
        return x
    return composed


def l2_is_function(pairs):
    seen = {}
    for x, y in pairs:
        if x in seen and seen[x] != y:  # same input, different output
            return False
        seen[x] = y
    return True


def l3_average_rate(f, a, b):
    if a == b:
        raise ValueError("a and b must differ")
    return (f(b) - f(a)) / (b - a)


def l3_slope_at(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)       # symmetric: error ~ h^2


def l4_numeric_inverse(f, y, lo, hi, tol=1e-12):
    if not (f(lo) <= y <= f(hi)):
        raise ValueError("y is outside the range of f on [lo, hi]")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if f(mid) < y:
            lo = mid                         # the solution is in the right half
        else:
            hi = mid
    return (lo + hi) / 2


def l5_softmax_temperature(logits, T=1.0):
    if T <= 0:
        raise ValueError("temperature must be positive")
    z = [v / T for v in logits]
    m = max(z)
    e = [math.exp(v - m) for v in z]          # largest exponent is e**0 = 1
    total = sum(e)
    return [v / total for v in e]


def l6_transform(f, a=1.0, b=1.0, h=0.0, k=0.0):
    return lambda x: a * f(b * (x - h)) + k
    # For f(x) = x^2 this is a (x - h)^2 + k: a square is never negative, so
    # for a > 0 the smallest value is k, reached when x = h (vertex (h, k)).


if __name__ == "__main__":
    f, g = (lambda x: 2 * x + 1), (lambda x: x ** 2)
    print(l1_compose(f, g)(2), l1_compose(g, f)(2))
    print(l2_is_function([(0, 1), (0, -1)]), l2_is_function([(0, 1), (1, 1)]))
    print(l3_average_rate(g, 1, 3), round(l3_slope_at(g, 1), 6))
    sig = lambda x: 1 / (1 + math.exp(-x))
    print(round(l4_numeric_inverse(sig, 0.8, -10, 10), 6), round(math.log(4), 6))
    print([round(p, 4) for p in l5_softmax_temperature([2, 1, 0], 0.5)])
    print(l6_transform(g, a=-2, h=1, k=3)(1))
