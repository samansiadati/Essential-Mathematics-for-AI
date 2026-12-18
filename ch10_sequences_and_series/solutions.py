"""Chapter 10: solutions to the coding exercises (L1-L6)."""
import math
from fractions import Fraction

import numpy as np


def _exact(x):
    return Fraction(x) if isinstance(x, (int, Fraction)) else x


def l1_classify(seq):
    s = [_exact(x) for x in seq]
    if len(s) < 3:
        raise ValueError("need at least 3 terms")
    out = {}
    diffs = {s[k + 1] - s[k] for k in range(len(s) - 1)}
    if len(diffs) == 1:                                   # one common difference
        out["arithmetic"] = diffs.pop()
    if all(x != 0 for x in s):                            # ratios need non-zero terms
        ratios = {s[k + 1] / s[k] for k in range(len(s) - 1)}
        if len(ratios) == 1:
            out["geometric"] = ratios.pop()
    return out


def l2_geometric_sum(a1, r, n):
    a1, r = _exact(a1), _exact(r)
    if r == 1:
        return n * a1                                     # 1 - r = 0: count the terms
    return a1 * (1 - r ** n) / (1 - r)


def l3_terms_needed(a1, r, eps):
    a1, r = float(a1), float(r)
    if abs(r) >= 1:
        raise ValueError("needs |r| < 1")
    if r == 0 or a1 == 0:
        return 1

    def err(n):
        return abs(a1 * r ** n / (1 - r))

    n = max(1, math.floor(math.log(eps * abs(1 - r) / abs(a1)) / math.log(abs(r))) + 1)
    while err(n) >= eps:                                  # repair the float boundary
        n += 1
    while n > 1 and err(n - 1) < eps:
        n -= 1
    return n


def l4_discounted_return(rewards, gamma):
    return sum(r * gamma ** t for t, r in enumerate(rewards))


def l4_effective_horizon(gamma, coverage=0.95):
    n = max(1, math.ceil(math.log(1 - coverage) / math.log(gamma)))
    while 1 - gamma ** n < coverage:
        n += 1
    while n > 1 and 1 - gamma ** (n - 1) >= coverage:
        n -= 1
    return n


def l5_ema(xs, beta=0.9, bias_correction=True):
    m, out = 0.0, []
    for t, x in enumerate(xs, start=1):
        m = beta * m + (1 - beta) * x
        out.append(m / (1 - beta ** t) if bias_correction else m)
    return np.array(out)
    # m_t = (1 - beta) * sum_k beta^(t-k) x_k, and the weights add up to
    # 1 - beta^t, so dividing by it makes them add up to 1.


def l6_loan_schedule(principal, annual_rate, months):
    i = annual_rate / 12
    pay = principal / months if i == 0 else principal * i / (1 - (1 + i) ** (-months))
    balance, rows = principal, []
    for m in range(1, months + 1):
        interest = balance * i
        paid = pay - interest
        balance -= paid
        balance = 0.0 if abs(balance) < 1e-8 else balance
        rows.append((m, interest, paid, balance))
    return pay, rows
