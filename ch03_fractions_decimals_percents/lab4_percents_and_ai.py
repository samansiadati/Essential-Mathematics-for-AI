"""Chapter 3, Lab 4: Percents and fractions in AI code.

Run:  python lab4_percents_and_ai.py
"""
import math
from fractions import Fraction


def percent_change(old, new):
    return (new - old) / old * 100


def net_percent_change(changes):
    """Net percent change after successive percent changes."""
    factor = 1.0
    for c in changes:
        factor *= 1 + c / 100
    return (factor - 1) * 100


def metrics(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    def ratio(a, b):
        return a / b if b else 0.0
    return {
        "accuracy": ratio(tp + tn, total),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp),
        "baseline": ratio(max(tp + fn, tn + fp), total),
    }


def split_sizes(n, fractions):
    """Sizes of a split. All parts but the last are rounded down; the last
    part receives the remainder, so the sizes always add up to n."""
    sizes = [math.floor(n * f + 1e-9) for f in fractions[:-1]]
    return tuple(sizes) + (n - sum(sizes),)


def min_max(x, lo, hi):
    return (x - lo) / (hi - lo)


def smoothed(count, total, classes=2):
    """Laplace (add-one) smoothing."""
    return (count + 1) / (total + classes)


def main():
    print("=== Percent change ===")
    print("loss 0.50 -> 0.44:", round(percent_change(0.50, 0.44), 2), "%")
    print("accuracy 80% -> 86%: +", 86 - 80, "points,",
          round(percent_change(80, 86), 2), "% relative")
    print("+50% then -50%:", net_percent_change([50, -50]), "%")
    print("-10% five times:", round(net_percent_change([-10] * 5), 2), "%")
    print("error 10% -> 5%: error", percent_change(10, 5), "%, accuracy +",
          round(percent_change(90, 95), 2), "%")

    print("\n=== Confusion matrix metrics ===")
    for name, value in metrics(40, 10, 20, 930).items():
        print(f"{name:<12}{value:.4f}  ({value * 100:.1f}%)")

    print("\n=== Splitting data ===")
    print("10000, 70/15/15 ->", split_sizes(10000, (0.70, 0.15, 0.15)))
    n_train, n_val = split_sizes(1234, (0.8, 0.2))
    print("1234, 80/20     ->", (n_train, n_val),
          "| actual train fraction", round(n_train / 1234, 4))

    print("\n=== Dropout ===")
    p = 0.25
    print("keep prob", 1 - p, "| active of 512:", 512 * (1 - p),
          "| scale", Fraction(1) / Fraction(3, 4), "=", round(1 / (1 - p), 4))

    print("\n=== Ensemble weights ===")
    w, preds = [0.5, 0.3, 0.2], [0.8, 0.6, 0.9]
    print("weights sum:", round(sum(w), 10),
          "| combined:", round(sum(wi * pi for wi, pi in zip(w, preds)), 4))

    print("\n=== Min-max scaling ===")
    print("age 35 in [20, 60] ->", min_max(35, 20, 60))

    print("\n=== Laplace smoothing ===")
    print("prize | spam   raw", 6 / 40, "smoothed", round(smoothed(6, 40), 4))
    print("prize | ham    raw", 0 / 60, "smoothed", round(smoothed(0, 60), 4))

    print("\n=== Quantization ===")
    params = 7e9
    for bits in (32, 16, 8, 4):
        gb = params * bits / 8 / 1e9
        print(f"{bits:>2}-bit: {gb:5.1f} GB, {100 - bits / 32 * 100:5.1f}% less than float32")


if __name__ == "__main__":
    main()
