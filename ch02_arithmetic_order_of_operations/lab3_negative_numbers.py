"""Chapter 2, Lab 3: Negative numbers, signs, and remainders.

Run:  python lab3_negative_numbers.py
"""
import math


def main():
    print("=== Sign rules ===")
    for a, b in ((3, 4), (3, -4), (-3, 4), (-3, -4)):
        print(f"{a:>2} * {b:>2} = {a * b:>3}    {a:>2} / {b:>2} = {a / b:.2f}")

    print("\n=== Powers of negatives ===")
    print([(-2) ** k for k in range(1, 5)])
    print("-5 ** 2 =", -5 ** 2, "| (-5) ** 2 =", (-5) ** 2)
    print("2 ** -3 =", 2 ** -3)
    print("(-4) ** 0.5 ->", (-4) ** 0.5)      # complex, with a tiny real part
    try:
        math.sqrt(-4)
    except ValueError as err:
        print("math.sqrt(-4) raises:", err)

    print("\n=== Floor division and remainder with negatives ===")
    print("-7 // 3 =", -7 // 3, "| -7 % 3 =", -7 % 3)
    print("-17 // 5 =", -17 // 5, "| -17 % 5 =", -17 % 5)
    print("C-style (truncating) remainder: math.fmod(-7, 3) =",
          math.fmod(-7, 3))
    q, r = divmod(-7, 3)
    print("check -7 = 3*q + r:", 3 * q + r)

    print("\n=== Distributing a minus sign ===")
    a, b, c = 10, 6, 2
    print("a - (b - c) =", a - (b - c), "| a - b - c =", a - b - c)

    print("\n=== Gradient descent step: w <- w - lr * g ===")
    for w, lr, g in ((2.0, 0.1, -4.0), (-1.5, 0.2, 3.0)):
        print(f"w={w}, lr={lr}, g={g} -> new w = {w - lr * g:.2f}")


if __name__ == "__main__":
    main()
