"""Chapter 11, Lab 1: turning word problems into equations and solving them exactly.

Run:  python lab1_word_problems.py
"""
from fractions import Fraction as F


def linear_cost(base, rate, x):
    """C = base + rate * x  (a fixed fee plus a per-unit price)."""
    return base + rate * x


def phone_plan(x_gb, base=20, included=5, extra_rate=4):
    """A piecewise model: a flat fee covers `included` GB, then `extra_rate` per GB."""
    return base if x_gb <= included else base + extra_rate * (x_gb - included)


def meeting_time(distance, v1, v2):
    """Two objects start `distance` apart and move toward each other."""
    return F(distance) / (F(v1) + F(v2))


def catch_up_time(gap, v_fast, v_slow):
    """Time for the faster object to close a `gap` (needs v_fast > v_slow)."""
    if v_fast <= v_slow:
        raise ValueError("the chaser must be faster")
    return F(gap) / (F(v_fast) - F(v_slow))


def round_trip_speed(v_there, v_back):
    """Average speed over equal distances: the harmonic mean 2ab / (a + b)."""
    return 2 * F(v_there) * F(v_back) / (F(v_there) + F(v_back))


def combined_time(*times):
    """Hours to finish one job together. A negative time is a drain (work undone)."""
    rate = sum(F(1) / F(t) for t in times)
    if rate <= 0:
        raise ValueError("the job never finishes")
    return 1 / rate


def mixture_amount(volume, conc, add_conc, target):
    """Litres x of `add_conc` solution to add to `volume` litres of `conc` solution so
    that the result has concentration `target`:  conc*V + add*x = target*(V + x)."""
    if not (min(conc, add_conc) <= target <= max(conc, add_conc)) or target == add_conc:
        raise ValueError("target must lie between the two concentrations (and differ from the added one)")
    return F(volume) * (F(target) - F(conc)) / (F(add_conc) - F(target))


def percent_chain(start, changes_pct):
    """Values after successive percentage changes, and the net percentage change."""
    values = [F(start)]
    for p in changes_pct:
        values.append(values[-1] * (1 + F(p) / 100))
    return values, (values[-1] / values[0] - 1) * 100


def break_even(fixed, price, unit_cost):
    """Units that must be sold so that revenue equals cost."""
    if price <= unit_cost:
        raise ValueError("price must exceed the unit cost")
    return F(fixed) / (F(price) - F(unit_cost))


def solve_2x2(a1, b1, c1, a2, b2, c2):
    """Solve a1 x + b1 y = c1, a2 x + b2 y = c2 exactly (Cramer's rule)."""
    det = F(a1) * F(b2) - F(a2) * F(b1)
    if det == 0:
        raise ValueError("no unique solution")
    return ((F(c1) * F(b2) - F(c2) * F(b1)) / det, (F(a1) * F(c2) - F(a2) * F(c1)) / det)


def main():
    print("=== Linear models ===")
    print("ride share, 3 + 2 per mile, 10 miles:", linear_cost(3, 2, 10))
    print("pens and notebooks:", 2 * 4 + 3 * 5)
    print("revenue R(12) = 5000 + 200 t:", linear_cost(5000, 200, 12), "| users U(3) = 1000 * 2^3:", 1000 * 2 ** 3)
    print("phone plan 3, 5, 8 GB:", [phone_plan(x) for x in (3, 5, 8)])

    print("\n=== Motion ===")
    print("trains 300 miles apart at 50 and 70 mph meet after", float(meeting_time(300, 50, 70)), "h")
    print("60 mph with a 2 h head start vs 80 mph: caught after", catch_up_time(60 * 2, 80, 60), "h of chasing")
    print("60 mph out, 40 mph back: average", round_trip_speed(60, 40), "mph (not 50)")

    print("\n=== Work and rates ===")
    print("5 h and 3 h together:", combined_time(5, 3), "h =", float(combined_time(5, 3)))
    print("5 h, 3 h and 6 h together:", combined_time(5, 3, 6), "h")
    print("tank filled in 4 h, drained in 6 h:", combined_time(4, -6), "h")

    print("\n=== Mixtures ===")
    x = mixture_amount(4, F(1, 10), F(1, 2), F(1, 4))
    print("add", x, "L of 50% to 4 L of 10% to get 25%; total", 4 + x, "L")
    print("check:", F(1, 10) * 4 + F(1, 2) * x == F(1, 4) * (4 + x))
    p, q = solve_2x2(1, 1, 10, F(1, 10), F(1, 2), F(5, 2))
    print("10 L of 25% from 10% and 50%:", p, "L and", q, "L")

    print("\n=== Percentages ===")
    vals, net = percent_chain(100, [-20, 20])
    print("20% off then 20% on:", [float(v) for v in vals], "net", float(net), "%")
    print("to undo a 20% cut you need +", float(F(1) / F(4) * 100), "%")
    vals, net = percent_chain(1000, [10, 10, -10])
    print("+10%, +10%, -10% from 1000:", [float(v) for v in vals], "net", float(net), "%")

    print("\n=== Cost, revenue, break-even ===")
    n = break_even(12000, 25, 10)
    print("fixed 12000, price 25, unit cost 10: break even at", n, "units")
    print("profit at 1000 units:", (25 - 10) * 1000 - 12000)

    print("\n=== Two unknowns ===")
    a, c = solve_2x2(1, 1, 100, 12, 7, 1000)
    print("100 tickets, $1000: adults", a, "children", c)


if __name__ == "__main__":
    main()
