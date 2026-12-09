"""Chapter 3, Lab 1: Fractions.

Run:  python lab1_fractions.py
"""
from fractions import Fraction


def euclid_gcd(a, b):
    """Greatest common divisor by Euclid's algorithm."""
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def simplify(a, b):
    """Return (numerator, denominator) in lowest terms, with denominator > 0."""
    if b == 0:
        raise ZeroDivisionError("denominator is zero")
    g = euclid_gcd(a, b)
    a, b = a // g, b // g
    return (-a, -b) if b < 0 else (a, b)


def less_than(a, b, c, d):
    """True if a/b < c/d for positive denominators (cross-multiplication)."""
    return a * d < b * c


def to_mixed(a, b):
    """Improper fraction -> (whole, numerator, denominator)."""
    whole, rem = divmod(a, b)
    return whole, rem, b


def main():
    print("=== Euclid's algorithm and simplifying ===")
    print("gcd(48, 18) =", euclid_gcd(48, 18))
    print("simplify 48/18 ->", simplify(48, 18))
    print("simplify 84/-36 ->", simplify(84, -36))
    print("Fraction(48, 18) =", Fraction(48, 18))

    print("\n=== Comparing ===")
    print("5/7 < 7/10 ?", less_than(5, 7, 7, 10), "| 5/7 =", round(5 / 7, 3),
          "| 7/10 =", 7 / 10)

    print("\n=== Operations are exact ===")
    f = Fraction
    print("1/4 + 1/6 =", f(1, 4) + f(1, 6))
    print("5/6 - 3/8 =", f(5, 6) - f(3, 8))
    print("2/3 * 3/5 =", f(2, 3) * f(3, 5))
    print("4/7 / (2/3) =", f(4, 7) / f(2, 3))
    print("2 1/2 * 1 1/3 =", f(5, 2) * f(4, 3), "=", to_mixed(10, 3))
    print("wrong 'addition':", (1 + 1) / (4 + 6), "vs right:", 1 / 4 + 1 / 6)

    print("\n=== Pooling fractions: macro vs micro ===")
    a_correct, a_total = 8, 10
    b_correct, b_total = 90, 100
    macro = (a_correct / a_total + b_correct / b_total) / 2
    micro = (a_correct + b_correct) / (a_total + b_total)
    print("macro =", macro, "| micro =", round(micro, 4),
          "=", f(a_correct + b_correct, a_total + b_total))
    print("pooled lies between the two:",
          0.8 <= micro <= 0.9)


if __name__ == "__main__":
    main()
