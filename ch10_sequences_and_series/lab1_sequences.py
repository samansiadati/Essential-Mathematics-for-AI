"""Chapter 10, Lab 1: sequences, arithmetic and geometric sequences, exact sums.

Run:  python lab1_sequences.py
"""
import math
from fractions import Fraction


def _exact(x):
    """Keep ints and Fractions exact; leave floats alone."""
    return Fraction(x) if isinstance(x, (int, Fraction)) else x


def arithmetic_term(a1, d, n):
    """a_n = a_1 + (n - 1) d   (n = 1, 2, 3, ...)."""
    return _exact(a1) + (n - 1) * _exact(d)


def arithmetic_sum(a1, d, n):
    """S_n = n/2 * (2 a_1 + (n - 1) d)."""
    return Fraction(n, 2) * (2 * _exact(a1) + (n - 1) * _exact(d))


def geometric_term(a1, r, n):
    """a_n = a_1 * r^(n - 1)."""
    return _exact(a1) * _exact(r) ** (n - 1)


def geometric_sum(a1, r, n):
    """S_n = a_1 (1 - r^n) / (1 - r), and n * a_1 when r = 1."""
    a1, r = _exact(a1), _exact(r)
    if r == 1:
        return n * a1
    return a1 * (1 - r ** n) / (1 - r)


def recursive_terms(first, step, n):
    """First n terms of the sequence a_1 = first, a_(k+1) = step(a_k)."""
    terms, a = [], first
    for _ in range(n):
        terms.append(a)
        a = step(a)
    return terms


def fibonacci(n):
    """F_1 = F_2 = 1, F_(k+2) = F_(k+1) + F_k (iterative, exact integers)."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def binet(n):
    """Closed form F_n = round(phi^n / sqrt(5)); exact only while floats are."""
    phi = (1 + math.sqrt(5)) / 2
    return round(phi ** n / math.sqrt(5))


def classify(seq):
    """Return {"arithmetic": d}, {"geometric": r}, both, or {} for a list of
    at least 3 numbers. Geometric needs every term non-zero."""
    s = [_exact(x) for x in seq]
    if len(s) < 3:
        raise ValueError("need at least 3 terms")
    out = {}
    diffs = {s[k + 1] - s[k] for k in range(len(s) - 1)}
    if len(diffs) == 1:
        out["arithmetic"] = diffs.pop()
    if all(x != 0 for x in s):
        ratios = {s[k + 1] / s[k] for k in range(len(s) - 1)}
        if len(ratios) == 1:
            out["geometric"] = ratios.pop()
    return out


def sigma(f, m, n):
    """Sum of f(k) for k = m, m+1, ..., n  (sigma notation)."""
    return sum(f(k) for k in range(m, n + 1))


def first_within(f, limit, eps, max_n=10 ** 6):
    """Smallest n >= 1 with |f(n) - limit| < eps (an absolute-value inequality)."""
    for n in range(1, max_n + 1):
        if abs(f(n) - limit) < eps:
            return n
    return None


def main():
    print("=== Explicit versus recursive ===")
    explicit = [arithmetic_term(3, 2, n) for n in range(1, 9)]
    recursive = recursive_terms(Fraction(3), lambda a: a + 2, 8)
    print("explicit  a_n = 3 + 2(n-1):", [int(x) for x in explicit])
    print("recursive a_(n+1) = a_n + 2:", [int(x) for x in recursive], "| same:", explicit == recursive)
    print("geometric 5, 10, 20, ...  :", [int(x) for x in recursive_terms(5, lambda a: 2 * a, 6)])

    print("\n=== Arithmetic sequences and sums ===")
    print("Gauss: 1 + ... + 100 =", sum(range(1, 101)), "=", arithmetic_sum(1, 1, 100), "= 50 pairs of 101")
    print("20 tasks, first 2 min, each 0.5 min longer: total", arithmetic_sum(2, Fraction(1, 2), 20), "min")
    print("deposits 100, 110, 120, ... for 12 months: last", arithmetic_term(100, 10, 12),
          "| total saved", arithmetic_sum(100, 10, 12))

    print("\n=== Geometric sequences and sums ===")
    print("population 1000, doubling: after 10 years", geometric_term(1000, 2, 11))
    print("car worth 30000 losing 20% a year, after 5 years:", round(float(geometric_term(30000, 0.8, 6)), 2))
    print("binary tree, depth 9 (levels 0..9): nodes =", geometric_sum(1, 2, 10), "= 2^10 - 1")
    print("1 + 3 + 9 + 27 + 81 =", geometric_sum(1, 3, 5), "| r = 1:", geometric_sum(7, 1, 5))

    print("\n=== Sigma notation ===")
    n = 10
    print("sum k   =", sigma(lambda k: k, 1, n), "| n(n+1)/2           =", n * (n + 1) // 2)
    print("sum k^2 =", sigma(lambda k: k ** 2, 1, n), "| n(n+1)(2n+1)/6     =", n * (n + 1) * (2 * n + 1) // 6)
    print("sum k^3 =", sigma(lambda k: k ** 3, 1, n), "| (n(n+1)/2)^2        =", (n * (n + 1) // 2) ** 2)

    print("\n=== Which kind of sequence? ===")
    for seq in ([2, 5, 8, 11], [3, 6, 12, 24], [1, 4, 9, 16], [5, 5, 5, 5], [8, 4, 2, 1]):
        print(seq, "->", {k: str(v) for k, v in classify(seq).items()} or "neither")

    print("\n=== Fibonacci and a limit ===")
    print("F_1..F_10 :", [fibonacci(k) for k in range(1, 11)])
    print("Binet matches F_n for n = 1..70:", all(fibonacci(k) == binet(k) for k in range(1, 71)))
    phi = (1 + math.sqrt(5)) / 2
    print("F_(n+1)/F_n -> phi =", round(phi, 6), "| first n within 1e-6:",
          first_within(lambda k: fibonacci(k + 1) / fibonacci(k), phi, 1e-6))
    print("1/n -> 0: first n with |1/n| < 0.001 is", first_within(lambda k: 1 / k, 0, 1e-3))


if __name__ == "__main__":
    main()
