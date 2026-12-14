"""Chapter 7, Lab 1: Expanding, factoring, and checking identities.

Run:  python lab1_expand_factor.py
"""
import math
import random
import sympy as sp


def is_identity(f, g, trials=200, lo=-10.0, hi=10.0, tol=1e-9, seed=0):
    """Numerical test of an algebraic identity: do f and g agree at many
    random points? Points where either function fails (division by zero,
    square root of a negative number, ...) are skipped, because they lie
    outside the common domain. A False result is a proof that the
    identity is wrong; a True result is strong evidence, not a proof."""
    rng = random.Random(seed)
    tested = 0
    for _ in range(trials):
        x = rng.uniform(lo, hi)
        try:
            a, b = f(x), g(x)
        except (ZeroDivisionError, ValueError, OverflowError):
            continue
        tested += 1
        if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
            return False
    return tested > 0


def main():
    x, a, b = sp.symbols("x a b")

    print("=== Special products ===")
    print("(a+b)^2      =", sp.expand((a + b) ** 2))
    print("(a-b)^2      =", sp.expand((a - b) ** 2))
    print("(a+b)(a-b)   =", sp.expand((a + b) * (a - b)))
    print("(x+2)^3      =", sp.expand((x + 2) ** 3))
    print("Pascal row 3 :", [math.comb(3, k) for k in range(4)],
          "| row 5:", [math.comb(5, k) for k in range(6)])

    print("\n=== Factoring ===")
    for e in (6 * x ** 3 + 9 * x ** 2, x ** 2 + 5 * x + 6, x ** 2 - 9,
              6 * x ** 2 + 7 * x - 3, x ** 3 + 2 * x ** 2 + 3 * x + 6,
              x ** 3 - 8, x ** 2 + 6 * x + 9):
        print(f"{str(e):<28}->", sp.factor(e))
    print("x^2 + 4 over the reals :", sp.factor(x ** 2 + 4), "(does not factor)")

    print("\n=== Testing identities numerically ===")
    tests = {
        "(x+3)(x-5) = x^2 - 2x - 15": (lambda t: (t + 3) * (t - 5), lambda t: t ** 2 - 2 * t - 15),
        "(x+3)(x-5) = x^2 - 15     ": (lambda t: (t + 3) * (t - 5), lambda t: t ** 2 - 15),
        "(a+b)^2 = a^2 + b^2 (b=2) ": (lambda t: (t + 2) ** 2, lambda t: t ** 2 + 4),
        "(x^2-9)/(x-3) = x + 3     ": (lambda t: (t * t - 9) / (t - 3), lambda t: t + 3),
        "sqrt(x^2) = x             ": (lambda t: math.sqrt(t * t), lambda t: t),
        "sqrt(x^2) = |x|           ": (lambda t: math.sqrt(t * t), abs),
    }
    for name, (f, g) in tests.items():
        print(name, "->", is_identity(f, g))


if __name__ == "__main__":
    main()
