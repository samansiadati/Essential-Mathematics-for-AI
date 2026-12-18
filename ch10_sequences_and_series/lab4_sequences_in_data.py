"""Chapter 10, Lab 4: sequences in data: differences, cumulative sums, moving
averages, growth rates, compound interest and loans.

Run:  python lab4_sequences_in_data.py
"""
import math

import numpy as np


def moving_average(x, k):
    """Window means computed from partial sums: (S_(i+k) - S_i) / k."""
    x = np.asarray(x, float)
    s = np.concatenate(([0.0], np.cumsum(x)))
    return (s[k:] - s[:-k]) / k


def fit_growth_rate(y):
    """Fit y_n = c * g^n by a straight line through log y_n; return (g, c)."""
    n = np.arange(len(y))
    slope, intercept = np.polyfit(n, np.log(y), 1)
    return math.exp(slope), math.exp(intercept)


def doubling_time(rate):
    """Periods needed to double at growth `rate` per period: ln 2 / ln(1 + rate)."""
    return math.log(2) / math.log(1 + rate)


def future_value(deposit, rate, periods):
    """Value after `periods` end-of-period deposits: d ((1+i)^n - 1) / i."""
    if rate == 0:
        return deposit * periods
    return deposit * ((1 + rate) ** periods - 1) / rate


def loan_payment(principal, annual_rate, months):
    """Level monthly payment P = L i / (1 - (1 + i)^-n) with i = annual_rate / 12."""
    i = annual_rate / 12
    if i == 0:
        return principal / months
    return principal * i / (1 - (1 + i) ** (-months))


def amortization(principal, annual_rate, months):
    """Rows (month, interest, principal_paid, balance) for a level-payment loan."""
    i = annual_rate / 12
    pay = loan_payment(principal, annual_rate, months)
    balance, rows = principal, []
    for m in range(1, months + 1):
        interest = balance * i
        paid = pay - interest
        balance -= paid
        balance = 0.0 if abs(balance) < 1e-8 else balance      # remove rounding dust
        rows.append((m, interest, paid, balance))
    return pay, rows


def main():
    print("=== Differences and cumulative sums are inverse operations ===")
    n = np.arange(1, 9)
    arith = 3 + 2 * (n - 1)
    geom = 5 * 2.0 ** (n - 1)
    print("arithmetic:", arith, "-> diff", np.diff(arith), "(constant)")
    print("geometric :", geom, "-> diff", np.diff(geom), "(again geometric, same ratio 2)")
    print("ratios    :", geom[1:] / geom[:-1])
    print("log of geometric -> diff:", np.round(np.diff(np.log(geom)), 6), "= ln 2 =", round(math.log(2), 6))
    print("cumsum(diff) + first term recovers the sequence:",
          bool(np.allclose(np.cumsum(np.diff(arith)) + arith[0], arith[1:])))

    print("\n=== Moving averages from partial sums ===")
    x = np.array([2.0, 4, 6, 8, 10, 12, 14])
    print("window 3 of an arithmetic sequence:", moving_average(x, 3), "(the middle terms)")
    rng = np.random.default_rng(0)
    noisy = np.arange(30) * 0.5 + rng.normal(0, 1, 30)
    ma = moving_average(noisy, 5)
    print("noisy line: std before", round(float(np.std(noisy - np.arange(30) * 0.5)), 3),
          "| after a 5-point average", round(float(np.std(ma - (np.arange(len(ma)) + 2) * 0.5)), 3))
    print("matches np.convolve:", bool(np.allclose(ma, np.convolve(noisy, np.ones(5) / 5, "valid"))))

    print("\n=== Estimating a growth rate from data ===")
    y = 100 * 1.05 ** np.arange(24) * np.exp(rng.normal(0, 0.01, 24))
    g, c = fit_growth_rate(y)
    print(f"true growth 1.05 per step, fitted {g:.4f}; start 100, fitted {c:.1f}")
    for r in (0.01, 0.06, 0.07, 0.10):
        print(f"growth {r:.0%}: doubling time {doubling_time(r):6.3f} periods | rule of 72 -> {72 / (100 * r):6.3f}")

    print("\n=== Compound interest and saving ===")
    print("1000 at 5% a year for 10 years:", round(1000 * 1.05 ** 10, 2))
    fv = future_value(100, 0.005, 12)
    sim = 0.0
    for _ in range(12):
        sim = sim * 1.005 + 100
    print("100 a month at 0.5% a month for a year:", round(fv, 2), "| step-by-step:", round(sim, 2), "| deposited 1200")

    print("\n=== A loan is a geometric series ===")
    pay, rows = amortization(10000, 0.06, 12)
    print(f"10,000 at 6% a year over 12 months: payment {pay:.2f}, total interest {12 * pay - 10000:.2f}")
    for m, interest, paid, bal in rows[:3] + rows[-1:]:
        print(f"month {m:>2}: interest {interest:7.2f} | principal {paid:7.2f} | balance {bal:9.2f}")
    pv = sum(pay * 1.005 ** (-k) for k in range(1, 13))
    print("present value of the 12 payments (a geometric sum):", round(pv, 2))


if __name__ == "__main__":
    main()
