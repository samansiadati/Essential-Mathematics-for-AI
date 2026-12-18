"""Chapter 10, Lab 2: partial sums, convergence and divergence of series.

Run:  python lab2_series_convergence.py
"""
import itertools
import math
from fractions import Fraction

import numpy as np

EULER_GAMMA = 0.5772156649015329


def partial_sums(terms):
    """S_1, S_2, ... for an iterable of terms."""
    return list(itertools.accumulate(terms))


def geometric_series_sum(a1, r):
    """a_1 / (1 - r), valid only for |r| < 1."""
    if abs(r) >= 1:
        raise ValueError("a geometric series converges only for |r| < 1")
    if isinstance(a1, (int, Fraction)) and isinstance(r, (int, Fraction)):
        return Fraction(a1) / (1 - Fraction(r))
    return a1 / (1 - r)


def repeating_decimal(nonrepeating, repeating):
    """The fraction equal to 0.<nonrepeating><repeating><repeating>...
    (both arguments are strings of digits)."""
    k, m = len(nonrepeating), len(repeating)
    whole = int(nonrepeating + repeating) if (nonrepeating + repeating) else 0
    head = int(nonrepeating) if nonrepeating else 0
    return Fraction(whole - head, 10 ** k * (10 ** m - 1))


def tail(a1, r, n):
    """S - S_n for a convergent geometric series: a_1 r^n / (1 - r)."""
    return a1 * r ** n / (1 - r)


def terms_needed(a1, r, eps):
    """Smallest n >= 1 with |S - S_n| < eps for a convergent geometric series."""
    a1, r = float(a1), float(r)
    if abs(r) >= 1:
        raise ValueError("needs |r| < 1")
    if r == 0 or a1 == 0:
        return 1
    n = max(1, math.floor(math.log(eps * abs(1 - r) / abs(a1)) / math.log(abs(r))) + 1)
    while abs(tail(a1, r, n)) >= eps:          # repair rounding at the boundary
        n += 1
    while n > 1 and abs(tail(a1, r, n - 1)) < eps:
        n -= 1
    return n


def harmonic(n):
    """H_n = 1 + 1/2 + ... + 1/n."""
    return float(np.sum(1.0 / np.arange(1, n + 1)))


def ratio_estimate(term, n=200):
    """|a_(n+1) / a_n| for a term given as an exact Fraction."""
    return float(abs(term(n + 1) / term(n)))


def main():
    print("=== Geometric series ===")
    print("1 + 1/2 + 1/4 + ...        =", geometric_series_sum(1, Fraction(1, 2)))
    print("0.3 + 0.03 + 0.003 + ...   =", geometric_series_sum(Fraction(3, 10), Fraction(1, 10)))
    print("0.999... =", repeating_decimal("", "9"), "| 0.2727... =", repeating_decimal("", "27"),
          "| 0.1666... =", repeating_decimal("1", "6"))
    s = partial_sums(Fraction(1, 2) ** k for k in range(10))
    print("partial sums of 1 + 1/2 + 1/4 + ...:", [str(x) for x in s[:5]], "...")
    print("S - S_n = tail:", float(2 - s[-1]), "=", tail(1.0, 0.5, 10))
    print("terms needed for error < 1e-6: ratio 1/2 ->", terms_needed(1, 0.5, 1e-6),
          "| 0.3 + 0.03 + ... ->", terms_needed(0.3, 0.1, 1e-6), "| ratio -0.9 ->", terms_needed(1, -0.9, 1e-6))
    try:
        geometric_series_sum(1, 1)
    except ValueError as err:
        print("r = 1 is refused:", err)

    print("\n=== The harmonic series diverges (slowly) ===")
    for n in (10, 100, 1000, 10 ** 6):
        print(f"H_{n:<8} = {harmonic(n):9.4f}   ln n + gamma = {math.log(n) + EULER_GAMMA:9.4f}")
    h = np.cumsum(1.0 / np.arange(1, 2 ** 20 + 1))
    print("H_(2^k) >= 1 + k/2 for k = 1..20:", all(h[2 ** k - 1] >= 1 + k / 2 for k in range(1, 21)))
    print("first n with H_n > 10:", int(np.argmax(h > 10)) + 1, "| estimate e^(10 - gamma) =",
          round(math.exp(10 - EULER_GAMMA)), "| H_n > 20 needs about", f"{math.exp(20 - EULER_GAMMA):.3e}", "terms")

    print("\n=== p-series: 1/n^2 converges, 1/n does not ===")
    n = np.arange(1, 10 ** 6 + 1, dtype=float)
    s2 = np.sum(1 / n ** 2)
    print("sum 1/n^2 up to 10^6 =", round(float(s2), 6), "| pi^2/6 =", round(math.pi ** 2 / 6, 6),
          "| tail is below 1/10^6:", math.pi ** 2 / 6 - s2 < 1e-6)

    print("\n=== Alternating series: the error is below the next term ===")
    ok = True
    for m in range(1, 1001):
        sm = sum((-1) ** (k + 1) / k for k in range(1, m + 1))
        ok &= abs(sm - math.log(2)) <= 1 / (m + 1)
    print("1 - 1/2 + 1/3 - ... -> ln 2 =", round(math.log(2), 6), "| bound holds for n = 1..1000:", ok)

    print("\n=== e as a series ===")
    total, term, k = 0.0, 1.0, 0
    while term >= 1e-12:
        total += term
        k += 1
        term /= k
    print(f"sum 1/k! with {k} terms = {total:.12f} | e = {math.e:.12f}")

    print("\n=== Ratio test ===")
    tests = {
        "1/n!": lambda n: Fraction(1, math.factorial(n)),
        "2^n/n!": lambda n: Fraction(2 ** n, math.factorial(n)),
        "n^2/2^n": lambda n: Fraction(n * n, 2 ** n),
        "1/n": lambda n: Fraction(1, n),
        "3^n/n^2": lambda n: Fraction(3 ** n, n * n),
    }
    for name, f in tests.items():
        rho = ratio_estimate(f)
        verdict = "converges" if rho < 0.99 else ("diverges" if rho > 1.01 else "inconclusive (ratio -> 1)")
        print(f"a_n = {name:<8} ratio at n = 200: {rho:.4f} -> {verdict}")

    print("\n=== Telescoping: sum 1/(k(k+1)) = 1 - 1/(n+1) ===")
    print(all(sum(Fraction(1, k * (k + 1)) for k in range(1, m + 1)) == 1 - Fraction(1, m + 1)
              for m in range(1, 51)), "| n = 10:", sum(Fraction(1, k * (k + 1)) for k in range(1, 11)))


if __name__ == "__main__":
    main()
