"""Chapter 3, Lab 3: Why 0.1 is not exact, and comparing safely.

Run:  python lab3_floating_point.py
"""
import math
from decimal import Decimal
from fractions import Fraction
import numpy as np


def exactly_representable(a, b):
    """True if a/b is stored exactly as a binary float (denominator in
    lowest terms is a power of two)."""
    d = Fraction(a, b).denominator
    return d & (d - 1) == 0


def nearly_equal(x, y, rel_tol=1e-9, abs_tol=1e-12):
    return math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)


def main():
    print("=== What is actually stored ===")
    print("Fraction(0.1) =", Fraction(0.1))
    print("Decimal(0.1)  =", str(Decimal(0.1))[:34] + "...")
    print("float32(0.1)  =", float(np.float32(0.1)))
    print("(0.1).as_integer_ratio() =", (0.1).as_integer_ratio())

    print("\n=== Which fractions are exact in binary? ===")
    for a, b in ((1, 2), (3, 8), (1, 16), (1, 5), (1, 10), (1, 3)):
        print(f"{a}/{b}: exact = {exactly_representable(a, b)}")

    print("\n=== Errors accumulate ===")
    total = 0.0
    for _ in range(10):
        total += 0.1
    print("ten times 0.1 =", total, "| == 1.0 ?", total == 1.0)
    print("0.1 * 3 =", 0.1 * 3)

    print("\n=== Comparing safely ===")
    print("0.1 + 0.2 == 0.3          :", 0.1 + 0.2 == 0.3)
    print("isclose (relative only)   :", math.isclose(0.1 + 0.2, 0.3))
    print("isclose(1e-12, 0.0)       :", math.isclose(1e-12, 0.0))
    print("isclose(..., abs_tol=1e-9):", math.isclose(1e-12, 0.0, abs_tol=1e-9))
    print("nearly_equal(1e-12, 0.0)  :", nearly_equal(1e-12, 0.0))

    print("\n=== Exact alternatives ===")
    print("Fraction:", Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10))
    print("Decimal :", Decimal("0.1") + Decimal("0.2") == Decimal("0.3"))
    print("1.10 + 2.20 (float)  :", 1.10 + 2.20)
    print("1.10 + 2.20 (Decimal):", Decimal("1.10") + Decimal("2.20"))


if __name__ == "__main__":
    main()
