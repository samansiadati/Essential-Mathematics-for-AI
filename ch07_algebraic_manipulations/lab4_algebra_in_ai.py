"""Chapter 7, Lab 4: Algebra that makes AI computations work.

Run:  python lab4_algebra_in_ai.py
"""
import math
import numpy as np


def least_squares_slope(xs, ys):
    """Best w for y ~ w x by completing the square:
    L(w) = (sum x^2) w^2 - 2 (sum xy) w + sum y^2 has its vertex at
    w = sum(xy) / sum(x^2)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    return float((xs * ys).sum() / (xs ** 2).sum())


def squared_distances(A, B):
    """All squared Euclidean distances between rows of A and rows of B,
    using |a - b|^2 = |a|^2 - 2 a.b + |b|^2 (one matrix product, no loops)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    d2 = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)[None, :]
    return np.maximum(d2, 0.0)                 # rounding can give tiny negatives


def variance_naive(xs):
    xs = np.asarray(xs, float)
    return float((xs ** 2).mean() - xs.mean() ** 2)     # E[x^2] - (E[x])^2


def variance_welford(xs):
    """Welford's one-pass algorithm: stable, and needs no second pass."""
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return m2 / n


def softplus(z):
    """log(1 + e^z) without overflow: max(z, 0) + log1p(e^-|z|)."""
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def log_sigmoid(x):
    return -softplus(-x)                        # log(1/(1+e^-x)) = -log(1+e^-x)


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(v - m) for v in xs))


def main():
    print("=== Least squares through the origin by completing the square ===")
    xs, ys = [1, 2, 3], [2, 4, 5]
    w = least_squares_slope(xs, ys)
    sxy = sum(x * y for x, y in zip(xs, ys))
    sxx = sum(x * x for x in xs)
    syy = sum(y * y for y in ys)
    print("w* = sum(xy)/sum(x^2) =", f"{sxy}/{sxx} =", round(w, 4))
    print("minimum loss:", round(sum((y - w * x) ** 2 for x, y in zip(xs, ys)), 4),
          "= sum(y^2) - sum(xy)^2/sum(x^2) =", round(syy - sxy ** 2 / sxx, 4))
    print("NumPy lstsq agrees:", round(float(np.linalg.lstsq(np.array(xs, float)[:, None], ys, rcond=None)[0][0]), 4))

    print("\n=== Squared distances by expansion ===")
    a, b = np.array([[1, 2]]), np.array([[4, 6]])
    print("|a|^2 + |b|^2 - 2a.b =", squared_distances(a, b)[0, 0], "| direct:", ((a - b) ** 2).sum())
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(300, 16)), rng.normal(size=(200, 16))
    direct = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    print("300 x 200 distances agree:", np.allclose(squared_distances(A, B), direct))

    print("\n=== Variance: a formula that is right on paper ===")
    data = np.array([2, 4, 4, 4, 5, 5, 7, 9], float)
    print("small data  : naive", variance_naive(data), "| Welford", variance_welford(data))
    big = 1e9 + np.array([4, 7, 13, 16.0])
    print("offset 1e9  : naive", variance_naive(big), "| Welford", variance_welford(big),
          "| true 22.5")
    print("(a negative variance is impossible: cancellation destroyed the digits)")

    print("\n=== Equivalent forms of the sigmoid and its log ===")
    x = 2.0
    print("1/(1+e^-x) =", round(1 / (1 + math.exp(-x)), 6),
          "| e^x/(1+e^x) =", round(math.exp(x) / (1 + math.exp(x)), 6))
    try:
        math.log(1 / (1 + math.exp(1000)))      # log sigmoid(-1000), naively
    except OverflowError:
        print("naive log(sigmoid(-1000)) -> OverflowError")
    print("stable log_sigmoid(-1000) =", log_sigmoid(-1000.0))
    print("logsumexp([1000, 1001])   =", round(logsumexp([1000, 1001]), 4))


if __name__ == "__main__":
    main()
