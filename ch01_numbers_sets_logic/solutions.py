"""Chapter 1: solutions to the coding exercises (L1-L6)."""
import itertools
import numpy as np


def l1_float32_limits():
    info = np.finfo(np.float32)
    return float(info.max), float(info.tiny)


def l2_is_subset(a, b):
    return all(x in b for x in a)


def l3_truth_table(f, n):
    return [(vals, bool(f(*vals)))
            for vals in itertools.product([True, False], repeat=n)]


def l4_full_adder(a, b, carry_in):
    s1 = a ^ b
    total = s1 ^ carry_in
    carry_out = (a & b) | (s1 & carry_in)
    return total, carry_out


def l4_add_8bit(x, y):
    carry, result = 0, 0
    for i in range(8):
        bit, carry = l4_full_adder((x >> i) & 1, (y >> i) & 1, carry)
        result |= bit << i
    return result


def l5_precision_recall(predicted, actual, zero_division=0.0):
    predicted, actual = set(predicted), set(actual)
    hits = len(predicted & actual)
    # If nothing was predicted (or nothing is positive) the ratio is
    # undefined; we return zero_division and let the caller decide.
    precision = hits / len(predicted) if predicted else zero_division
    recall = hits / len(actual) if actual else zero_division
    return precision, recall


def l6_first_unrepresentable_successor():
    # float64 has a 53-bit significand: every integer up to 2**53 is exact,
    # but 2**53 + 1 is not.
    n = 2**53
    assert float(n) + 1 == float(n)
    return n


if __name__ == "__main__":
    print(l1_float32_limits())
    print(l2_is_subset({1, 2}, {1, 2, 3}))
    print(l3_truth_table(lambda p, q: (not p) or q, 2))
    print(l4_add_8bit(100, 55))
    print(l5_precision_recall(set(), {1, 2}))
    print(l6_first_unrepresentable_successor())
