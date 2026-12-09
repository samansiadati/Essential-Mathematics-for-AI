"""Chapter 2: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_quotient_remainder(a, b):
    """L1: return (q, r) with a = b*q + r and 0 <= r < b, for b > 0 and any
    integer a (including negative). Do not use //, % or divmod; use only
    addition and subtraction."""
    raise NotImplementedError


def l2_c_style_remainder(a, b):
    """L2: remainder whose sign follows the dividend a (as in C and Java),
    using Python's % operator. For example (-7, 3) -> -1 and (7, -3) -> 1."""
    raise NotImplementedError


def l3_log_sum_exp(xs):
    """L3: compute log(sum(exp(x) for x in xs)) without overflow.
    Test with [1000, 1001]; the naive formula gives inf."""
    raise NotImplementedError


def l4_log_softmax(xs):
    """L4: return log(softmax(xs)) as a list, computed stably
    (hint: use your log-sum-exp)."""
    raise NotImplementedError


def l5_kahan_sum(xs):
    """L5: compensated (Kahan) summation. Compare it with a plain
    `total += v` loop on [0.1] * 1_000_000. (Python 3.12+ already uses a
    compensated algorithm inside sum(), so use a loop for the comparison.)"""
    raise NotImplementedError


def l6_to_base(n, base):
    """L6 (challenge): convert a non-negative integer n to a string in the
    given base (2 to 16) using repeated division with remainder. Compare
    with bin(), oct() and hex()."""
    raise NotImplementedError
