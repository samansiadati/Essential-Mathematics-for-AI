"""Chapter 3: solutions to the coding exercises (L1-L6)."""
import math
from fractions import Fraction


def l1_simplify(a, b):
    if b == 0:
        raise ZeroDivisionError("denominator is zero")
    x, y = abs(a), abs(b)
    while y:                      # Euclid's algorithm
        x, y = y, x % y
    a, b = a // x, b // x
    return (-a, -b) if b < 0 else (a, b)


def l2_decimal_expansion(a, b):
    integer, r = divmod(a, b)
    digits, seen = [], {}
    while r != 0 and r not in seen:
        seen[r] = len(digits)     # position where this remainder first occurs
        r *= 10
        digits.append(str(r // b))
        r %= b
    if r == 0:
        return str(integer), "".join(digits), ""
    start = seen[r]               # the cycle starts where r first appeared
    return str(integer), "".join(digits[:start]), "".join(digits[start:])


def l3_repeating_to_fraction(non_repeating, repeating):
    m, n = len(non_repeating), len(repeating)
    head = int(non_repeating or "0")
    if n == 0:
        return Fraction(head, 10 ** m)
    # shift by 10^(m+n) and by 10^m, then subtract (the book's trick)
    return Fraction(int(non_repeating + repeating) - head,
                    10 ** m * (10 ** n - 1))


def l4_percent_change(old, new):
    return (new - old) / old * 100


def l4_net_change(changes):
    factor = 1.0
    for c in changes:
        factor *= 1 + c / 100     # percent changes multiply
    return (factor - 1) * 100


def l5_metrics(tp, fp, fn, tn):
    total = tp + fp + fn + tn

    def ratio(num, den):
        # If nothing was predicted positive (or nothing is positive) the
        # ratio is undefined; 0.0 is a conservative, documented choice.
        return num / den if den else 0.0

    return {
        "accuracy": ratio(tp + tn, total),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp),
        "baseline": ratio(max(tp + fn, tn + fp), total),
    }


def _prime_factors(n):
    factors, p = set(), 2
    while p * p <= n:
        while n % p == 0:
            factors.add(p)
            n //= p
        p += 1
    if n > 1:
        factors.add(n)
    return factors


def l6_is_terminating(a, b, base=10):
    d = Fraction(a, b).denominator          # lowest terms
    for p in _prime_factors(base):
        while d % p == 0:
            d //= p
    return d == 1


if __name__ == "__main__":
    print(l1_simplify(84, -36))
    print(l2_decimal_expansion(1, 6), l2_decimal_expansion(1, 7))
    print(l3_repeating_to_fraction("08", "3"))
    print(l4_percent_change(0.5, 0.44), l4_net_change([50, -50]))
    print(l5_metrics(40, 10, 20, 930))
    print([n for n in range(1, 21) if l6_is_terminating(1, n)])
    print([n for n in range(1, 21) if l6_is_terminating(1, n, 2)])
