"""Chapter 2: solutions to the coding exercises (L1-L6)."""
import math


def l1_quotient_remainder(a, b):
    assert b > 0
    q = 0
    while a < 0:          # move a up into the range [0, b)
        a += b
        q -= 1
    while a >= b:         # then count how many b's fit
        a -= b
        q += 1
    return q, a


def l2_c_style_remainder(a, b):
    r = abs(a) % abs(b)
    return r if a >= 0 else -r


def l3_log_sum_exp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def l4_log_softmax(xs):
    lse = l3_log_sum_exp(xs)
    return [x - lse for x in xs]


def l5_kahan_sum(xs):
    total = comp = 0.0
    for v in xs:
        y = v - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return total


def l6_to_base(n, base):
    assert n >= 0 and 2 <= base <= 16
    digits = "0123456789abcdef"
    if n == 0:
        return "0"
    out = []
    while n > 0:
        n, r = divmod(n, base)
        out.append(digits[r])
    return "".join(reversed(out))


if __name__ == "__main__":
    print(l1_quotient_remainder(-17, 5))
    print(l2_c_style_remainder(-7, 3), l2_c_style_remainder(7, -3))
    print(l3_log_sum_exp([1000, 1001]))
    print([round(v, 4) for v in l4_log_softmax([1000, 1001])])
    print(l5_kahan_sum([0.1] * 1_000_000))
    print(l6_to_base(255, 2), l6_to_base(255, 16), l6_to_base(255, 8))
