"""Chapter 4, Lab 1: Ratios.

Run:  python lab1_ratios.py
"""
from fractions import Fraction
from functools import reduce
from math import gcd


def _lcm(a, b):
    return a * b // gcd(a, b)


def simplify_ratio(*terms):
    """Simplify a ratio with any number of terms. Terms may be ints, floats
    (read as decimals, so 0.6 means exactly 3/5) or Fractions."""
    fr = [Fraction(str(t)) for t in terms]
    scale = reduce(_lcm, (f.denominator for f in fr))
    ints = [int(f * scale) for f in fr]
    g = reduce(gcd, ints)
    return tuple(i // g for i in ints)


def part_to_whole(*terms):
    """Part-to-part ratio a:b:c -> fractions of the whole."""
    total = sum(terms)
    return [Fraction(t, total) for t in terms]


def combine_ratios(ab, bc):
    """Combine A:B and B:C into A:B:C by equalizing the shared term B."""
    (a, b1), (b2, c) = ab, bc
    m = _lcm(b1, b2)
    return simplify_ratio(a * (m // b1), m, c * (m // b2))


def split_in_ratio(total, *parts):
    one = total / sum(parts)
    return [p * one for p in parts]


def main():
    print("=== Simplifying ===")
    print("18:24            ->", simplify_ratio(18, 24))
    print("45:60:75         ->", simplify_ratio(45, 60, 75))
    print("0.6:1.5          ->", simplify_ratio(0.6, 1.5))
    print("2/3 : 5/6        ->", simplify_ratio(Fraction(2, 3), Fraction(5, 6)))

    print("\n=== Part-to-part to part-to-whole ===")
    print("defective:good = 1:4 ->", [str(f) for f in part_to_whole(1, 4)],
          "= 20% defective")
    print("minority:majority = 1:3 ->", [str(f) for f in part_to_whole(1, 3)])

    print("\n=== Combining ratios ===")
    print("A:B = 2:3, B:C = 4:5 ->", combine_ratios((2, 3), (4, 5)))

    print("\n=== Splitting a quantity ===")
    print("1200 in 3:1:1      ->", split_in_ratio(1200, 3, 1, 1))
    print("50M docs in 6:3:1  ->", split_in_ratio(50_000_000, 6, 3, 1))

    print("\n=== Rates and unit rates ===")
    rate = 12_000 / (8 * 60)
    print("12,000 images in 8 min ->", rate, "images/second")
    print("45,000 images take", 45_000 / rate / 60, "minutes")
    print("30 images in 2 s ->", 30 / 2, "images/second (slower)")


if __name__ == "__main__":
    main()
