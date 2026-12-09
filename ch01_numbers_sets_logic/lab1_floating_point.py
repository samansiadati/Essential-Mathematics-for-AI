"""Chapter 1, Lab 1: Numbers and floating-point arithmetic.

Run:  python lab1_floating_point.py
"""
import math
import numpy as np
from fractions import Fraction


def main():
    print("=== Types of numbers ===")
    print(type(7), type(7 / 2), type(2 + 3j))

    print("\n=== Decimal fractions are only approximated ===")
    print("0.1 + 0.2 =", 0.1 + 0.2)
    print("0.1 + 0.2 == 0.3 ?", 0.1 + 0.2 == 0.3)
    print("math.isclose:", math.isclose(0.1 + 0.2, 0.3))
    print("Fraction is exact:",
          Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10))

    print("\n=== Machine epsilon and range ===")
    for dt in (np.float16, np.float32, np.float64):
        info = np.finfo(dt)
        print(f"{dt.__name__}: eps = {info.eps}, max = {info.max}")

    print("\n=== Integer overflow ===")
    print("uint8: 255 + 1 ->", np.array([255], dtype=np.uint8) + np.uint8(1))
    print("int32: max + 1 ->",
          np.array([2**31 - 1], dtype=np.int32) + np.int32(1))
    print("Python int is unbounded: 2**100 =", 2**100)

    print("\n=== Lost precision and underflow ===")
    print("(1e16 + 1) - 1e16 =", (1e16 + 1) - 1e16)
    print("product of 1000 x 0.1 =", math.prod([0.1] * 1000))
    print("sum of logs =",
          round(sum(math.log(0.1) for _ in range(1000)), 2))


if __name__ == "__main__":
    main()
