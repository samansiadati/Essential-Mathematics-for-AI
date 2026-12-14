"""Chapter 7, Lab 2: Rational expressions, radicals, and extraneous solutions.

Run:  python lab2_rational_equations.py
"""
import math
import sympy as sp


def valid_solutions(residual, candidates, tol=1e-9):
    """Keep only the candidates that satisfy the ORIGINAL equation.
    `residual(x)` returns left side minus right side of the original
    equation; a candidate for which it cannot be evaluated is rejected."""
    good = []
    for c in candidates:
        try:
            if abs(residual(c)) < tol:
                good.append(c)
        except (ZeroDivisionError, ValueError):
            pass
    return good


def main():
    x = sp.symbols("x")

    print("=== Simplifying rational expressions ===")
    print("(x^2-9)/(x^2-x-6)  ->", sp.cancel((x ** 2 - 9) / (x ** 2 - x - 6)))
    print("1/x + 1/(x+1)      ->", sp.together(1 / x + 1 / (x + 1)))
    print("(x/(x+1)) / (2/(x+1)) ->", sp.simplify((x / (x + 1)) / (2 / (x + 1))))
    print("domain warning: (x^2-9)/(x-3) equals x+3 only for x != 3")

    print("\n=== Radicals ===")
    print("6/(3+sqrt3)  ->", sp.radsimp(6 / (3 + sp.sqrt(3))))
    print("1/sqrt2      ->", sp.radsimp(1 / sp.sqrt(2)))
    print("sqrt(50)     ->", sp.sqrt(50))
    print("sqrt(a^2+b^2) vs a+b for (3,4):", math.sqrt(3 ** 2 + 4 ** 2), "vs", 3 + 4)

    print("\n=== Rational equation with an extraneous solution ===")
    # x/(x-2) = 2/(x-2) + 3
    res = lambda t: t / (t - 2) - (2 / (t - 2) + 3)
    cleared = sp.solve(sp.Eq(x, 2 + 3 * (x - 2)), x)          # after multiplying by (x-2)
    print("after clearing denominators, candidates:", cleared)
    print("valid in the original equation        :", valid_solutions(res, [float(c) for c in cleared]))

    print("\n=== Radical equation: sqrt(x+2) = x ===")
    res = lambda t: math.sqrt(t + 2) - t
    candidates = sp.solve(sp.Eq(x + 2, x ** 2), x)             # after squaring both sides
    print("after squaring, candidates:", candidates)
    print("valid                      :", valid_solutions(res, [float(c) for c in candidates]))

    print("\n=== A rational equation with two valid solutions ===")
    res = lambda t: 1 / t + 1 / (t + 1) - 5 / 6
    sols = sp.solve(sp.Eq(1 / x + 1 / (x + 1), sp.Rational(5, 6)), x)
    print("solutions:", sols, "| both valid:", valid_solutions(res, [float(s) for s in sols]))

    print("\n=== Quadratic in form: x^4 - 5x^2 + 4 = 0 ===")
    u = sp.symbols("u")
    us = sp.solve(u ** 2 - 5 * u + 4, u)
    print("u = x^2 gives u =", us, "-> x =", sorted(sp.solve(x ** 4 - 5 * x ** 2 + 4, x)))


if __name__ == "__main__":
    main()
