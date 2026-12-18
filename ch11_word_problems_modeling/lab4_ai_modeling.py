"""Chapter 11, Lab 4: modeling for AI (regression, n-grams, A/B tests, cost models).

Run:  python lab4_ai_modeling.py
"""
import math
from collections import Counter, defaultdict

import numpy as np


def fit_linear_model(X, y):
    """Least squares with an intercept, via the normal equations (X'X) w = X'y."""
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.solve(A.T @ A, A.T @ y)


def bigram_model(tokens):
    """P(next | previous) estimated from counts: count(prev, next) / count(prev)."""
    counts = defaultdict(Counter)
    for prev, nxt in zip(tokens, tokens[1:]):
        counts[prev][nxt] += 1
    return {p: {w: c / sum(cs.values()) for w, c in cs.items()} for p, cs in counts.items()}


def sentence_probability(model, words):
    """Product of the bigram probabilities along the sentence (0 if unseen)."""
    prob = 1.0
    for prev, nxt in zip(words, words[1:]):
        prob *= model.get(prev, {}).get(nxt, 0.0)
    return prob


def two_proportion_z(x1, n1, x2, n2):
    """z statistic for the difference of two conversion rates (pooled)."""
    p1, p2, p = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2)
    return (p2 - p1) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


def training_cost(params, tokens, gpus, peak_flops, utilization, price_per_gpu_hour):
    """Rule-of-thumb model: FLOPs = 6 * params * tokens; time = FLOPs / (gpus * peak * util).
    Returns (days, dollars)."""
    flops = 6 * params * tokens
    seconds = flops / (gpus * peak_flops * utilization)
    hours = seconds / 3600
    return hours / 24, hours * gpus * price_per_gpu_hour


def main():
    print("=== Linear regression: price = 50000 + 100 area + 2000 rooms ===")
    rng = np.random.default_rng(0)
    area = rng.uniform(600, 3000, 200)
    rooms = rng.integers(1, 7, 200).astype(float)
    price = 50000 + 100 * area + 2000 * rooms + rng.normal(0, 5000, 200)
    X = np.column_stack([area, rooms])
    w = fit_linear_model(X, price)
    print("fitted (intercept, per sq ft, per room):", np.round(w, 1))
    print("same as np.linalg.lstsq:", bool(np.allclose(w, np.linalg.lstsq(np.column_stack([np.ones(200), X]), price, rcond=None)[0])))
    print("prediction for 1500 sq ft, 3 rooms:", round(float(w @ [1, 1500, 3])), "| model:", 50000 + 100 * 1500 + 2000 * 3)

    print("\n=== A bigram language model ===")
    tokens = "the cat sat on the mat the cat ate the fish".split()
    model = bigram_model(tokens)
    print("P(. | the):", {k: round(v, 3) for k, v in model["the"].items()})
    print("most likely word after 'the':", max(model["the"], key=model["the"].get))
    print("P('the cat sat') =", round(sentence_probability(model, ["the", "cat", "sat"]), 4),
          "| P('the dog') =", sentence_probability(model, ["the", "dog"]))

    print("\n=== An A/B test ===")
    print("conversion 120/1000 vs 150/1000: absolute lift", 0.150 - 0.120, "| relative lift", round(0.150 / 0.120 - 1, 3))
    z = two_proportion_z(120, 1000, 150, 1000)
    print("z =", round(z, 3), "| |z| > 1.96:", abs(z) > 1.96)

    print("\n=== A training-cost model ===")
    days, dollars = training_cost(7e9, 1e12, 256, 3e14, 0.40, 2.0)
    print(f"7e9 parameters, 1e12 tokens, 256 GPUs at 40% of 3e14 FLOP/s: {days:.1f} days, ${dollars:,.0f}")
    days2, dollars2 = training_cost(7e9, 1e12, 512, 3e14, 0.40, 2.0)
    print(f"twice the GPUs: {days2:.1f} days, ${dollars2:,.0f} (same cost, half the time)")

    print("\n=== Servers as work rates ===")
    rates = [50, 30, 20]
    print("requests per second together:", sum(rates), "| time for 1,200,000 requests:",
          round(1_200_000 / sum(rates) / 3600, 2), "hours")


if __name__ == "__main__":
    main()
