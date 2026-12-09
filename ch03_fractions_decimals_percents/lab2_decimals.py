"""Chapter 3, Lab 2: Decimals, repeating expansions, and rounding.

Run:  python lab2_decimals.py
"""
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN
from fractions import Fraction


def decimal_expansion(a, b):
    """Long division of a/b (a >= 0, b > 0).
    Returns (integer_part, non_repeating_digits, repeating_digits)."""
    integer, r = divmod(a, b)
    digits, seen = [], {}
    while r != 0 and r not in seen:
        seen[r] = len(digits)
        r *= 10
        digits.append(str(r // b))
        r %= b
    if r == 0:
        return str(integer), "".join(digits), ""
    start = seen[r]
    return str(integer), "".join(digits[:start]), "".join(digits[start:])


def repeating_to_fraction(non_repeating, repeating):
    """0.<non_repeating><repeating repeating forever> as a Fraction."""
    m, n = len(non_repeating), len(repeating)
    head = int(non_repeating or "0")
    if n == 0:
        return Fraction(head, 10 ** m)
    return Fraction(int(non_repeating + repeating) - head,
                    10 ** m * (10 ** n - 1))


def sig_round(x, n):
    """Round x to n significant figures."""
    return float(f"{x:.{n - 1}e}")


def show(a, b):
    i, non, rep = decimal_expansion(a, b)
    text = f"{i}." + non + (f"({rep})" if rep else "")
    print(f"{a}/{b} = {text}")


def main():
    print("=== Decimal expansions (repeating block in parentheses) ===")
    for a, b in ((5, 8), (3, 40), (1, 3), (1, 6), (1, 12), (1, 7), (4, 11)):
        show(a, b)

    print("\n=== Repeating decimals back to fractions ===")
    print("0.(27)    =", repeating_to_fraction("", "27"))
    print("0.1(6)    =", repeating_to_fraction("1", "6"))
    print("0.08(3)   =", repeating_to_fraction("08", "3"))
    print("0.(9)     =", repeating_to_fraction("", "9"))

    print("\n=== Rounding ===")
    print("Python round(): ", round(0.5), round(1.5), round(2.5))
    for mode, name in ((ROUND_HALF_UP, "half up  "), (ROUND_HALF_EVEN, "half even")):
        print(name, [str(Decimal(s).quantize(Decimal("1"), rounding=mode))
                     for s in ("0.5", "1.5", "2.5")],
              "| 0.125 ->", Decimal("0.125").quantize(Decimal("0.01"), rounding=mode))
    print("round(0.125, 2) =", round(0.125, 2), "(exact tie, goes to even)")
    print("round(2.675, 2) =", round(2.675, 2), "(2.675 is stored a little below)")
    print("sig_round(0.004567, 2) =", sig_round(0.004567, 2))
    print("sig_round(3.14159, 3)  =", sig_round(3.14159, 3))


if __name__ == "__main__":
    main()
