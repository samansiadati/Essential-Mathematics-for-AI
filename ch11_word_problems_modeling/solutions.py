"""Chapter 11: solutions to the coding exercises (L1-L6)."""
from collections import Counter, defaultdict
from fractions import Fraction as F

import numpy as np


def l1_combined_time(times):
    rate = sum(F(1) / F(t) for t in times)          # rates add; a drain has a negative rate
    if rate <= 0:
        raise ValueError("the job never finishes")
    return 1 / rate


def l2_mixture_amount(volume, conc, add_conc, target):
    lo, hi = min(conc, add_conc), max(conc, add_conc)
    if not (lo <= target <= hi) or target == add_conc:
        raise ValueError("target must lie between the two concentrations")
    # conc V + add x = target (V + x)  ->  x (add - target) = V (target - conc)
    return F(volume) * (F(target) - F(conc)) / (F(add_conc) - F(target))


def l3_percent_chain(start, changes_pct):
    values = [F(start)]
    for p in changes_pct:
        values.append(values[-1] * (1 + F(p) / 100))
    return values, (values[-1] / values[0] - 1) * 100


def l4_solve_2x2(a1, b1, c1, a2, b2, c2):
    det = F(a1) * F(b2) - F(a2) * F(b1)
    if det == 0:
        raise ValueError("no unique solution")
    return ((F(c1) * F(b2) - F(c2) * F(b1)) / det,
            (F(a1) * F(c2) - F(a2) * F(c1)) / det)


def l5_fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    b = y.mean() - m * x.mean()
    ss_res = np.sum((y - (m * x + b)) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(m), float(b), float(1 - ss_res / ss_tot)


def l6_bigram_model(tokens):
    counts = defaultdict(Counter)
    for prev, nxt in zip(tokens, tokens[1:]):
        counts[prev][nxt] += 1
    return {p: {w: c / sum(cs.values()) for w, c in cs.items()} for p, cs in counts.items()}


def l6_sentence_probability(model, words):
    prob = 1.0
    for prev, nxt in zip(words, words[1:]):
        prob *= model.get(prev, {}).get(nxt, 0.0)
    return prob
