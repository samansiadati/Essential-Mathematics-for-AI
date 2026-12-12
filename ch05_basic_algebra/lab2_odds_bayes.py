"""Chapter 4, Lab 2: Odds, log-odds, Bayesian updating, and comparing groups.

Run:  python lab2_odds_bayes.py
"""
import math


def prob_to_odds(p):
    return p / (1 - p)


def odds_to_prob(odds):
    return odds / (1 + odds)


def logit(p):
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def posterior_probability(prior, sensitivity, specificity):
    """Probability of being truly positive after a positive test."""
    lr_positive = sensitivity / (1 - specificity)
    return odds_to_prob(prob_to_odds(prior) * lr_positive)


def compare_rates(success_a, n_a, success_b, n_b):
    """Difference, relative risk and odds ratio of group A versus group B."""
    pa, pb = success_a / n_a, success_b / n_b
    return {"difference": pa - pb,
            "relative_risk": pa / pb,
            "odds_ratio": prob_to_odds(pa) / prob_to_odds(pb)}


def pooled_rate(sizes, rates):
    """Weighted average of rates; weights are the group sizes (or their ratio)."""
    return sum(s * r for s, r in zip(sizes, rates)) / sum(sizes)


def main():
    print("=== Probability, odds, log-odds ===")
    print(f"{'p':>5} {'odds':>8} {'log-odds':>9}")
    for p in (0.1, 0.2, 0.5, 0.8, 0.9, 0.99):
        print(f"{p:>5} {prob_to_odds(p):>8.3f} {logit(p):>9.2f}")
    print("odds 3:2 -> p =", odds_to_prob(3 / 2))
    print("sigmoid(logit(0.8)) =", round(sigmoid(logit(0.8)), 10))

    print("\n=== Updating odds with a likelihood ratio ===")
    lr = 0.9 / (1 - 0.95)
    print("LR+ =", round(lr, 1))
    print("prior 1% -> posterior", round(posterior_probability(0.01, 0.9, 0.95), 4))
    print("prior 5%, LR 9 -> posterior", round(odds_to_prob(prob_to_odds(0.05) * 9), 4))

    print("\n=== A/B test: 30/100 versus 20/100 ===")
    for name, value in compare_rates(30, 100, 20, 100).items():
        print(f"{name:<14}{value:.4f}")

    print("\n=== Weighted averages ===")
    print("accuracy, sets 3:2 at 90% and 70%:", pooled_rate([3, 2], [0.9, 0.7]))
    print("label noise, sources 3:2 at 20% and 50%:", pooled_rate([3, 2], [0.2, 0.5]))


if __name__ == "__main__":
    main()
