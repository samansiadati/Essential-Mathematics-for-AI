"""Chapter 2, Lab 1: Arithmetic operations, laws, remainders, exponents, logs.

Run:  python lab1_arithmetic_operations.py
"""
import math
import numpy as np


def main():
    print("=== Laws of arithmetic ===")
    a, b, c = 5, 3, 2
    print("commutative:", a + b == b + a, a * b == b * a)
    print("distributive:", a * (b + c) == a * b + a * c)
    print("5 - 3 vs 3 - 5:", 5 - 3, 3 - 5)
    print("(8-4)-2 vs 8-(4-2):", (8 - 4) - 2, 8 - (4 - 2))
    print("(8/4)/2 vs 8/(4/2):", (8 / 4) / 2, 8 / (4 / 2))

    print("\n=== Division by zero ===")
    try:
        1 / 0.0
    except ZeroDivisionError as err:
        print("Python raises:", err)
    with np.errstate(divide="ignore", invalid="ignore"):
        print("NumPy 1/0 ->", np.float64(1) / 0.0,
              "| 0/0 ->", np.float64(0) / 0.0)

    print("\n=== Quotient and remainder ===")
    print("17 // 5, 17 % 5 =", 17 // 5, 17 % 5)
    print("divmod(17, 5) =", divmod(17, 5))
    q, r = divmod(47, 5)
    print("47 = 5*q + r ->", q, r, 5 * q + r == 47)

    print("\n=== Exponents and roots ===")
    print("2**3 * 2**4 / 2**5 =", 2**3 * 2**4 / 2**5)
    print("8 ** (2/3) =", round(8 ** (2 / 3), 10))
    print("16 ** -0.5 =", 16 ** -0.5)
    print("2 ** 3 ** 2 =", 2 ** 3 ** 2, "| (2**3)**2 =", (2**3) ** 2)

    print("\n=== Logarithms ===")
    print("log2(8) =", math.log2(8), "| log10(1000) =", math.log10(1000))
    print("log2(1/8) =", math.log2(1 / 8), "| ln(e**5) =", math.log(math.e**5))
    x, y = 6.0, 7.0
    print("log(xy) = log x + log y:",
          math.isclose(math.log(x * y), math.log(x) + math.log(y)))
    try:
        math.log(0)
    except ValueError as err:
        print("math.log(0) raises:", err)

    print("\n=== Scientific notation and memory ===")
    print(f"{175_000_000_000:.2e}   {0.00042:.1e}")
    params = 7e9
    for name, nbytes in (("float32", 4), ("float16", 2)):
        print(f"{name}: {params * nbytes / 1e9:.0f} GB")


if __name__ == "__main__":
    main()
