"""Chapter 4, Lab 4: Class imbalance, resampling, and fairness audits.

Run:  python lab4_imbalance_fairness.py
"""
import numpy as np


def imbalance_ratio(counts):
    return max(counts) / min(counts)


def class_weights(counts):
    """w_c = N / (K * n_c): inversely proportional to class frequency."""
    n, k = sum(counts), len(counts)
    return [n / (k * c) for c in counts]


def stratified_counts(counts, train_fraction):
    """Per-class training and validation counts that keep the class ratio."""
    train = [round(c * train_fraction) for c in counts]
    return train, [c - t for c, t in zip(counts, train)]


def selection_rates(selected, totals):
    return [s / t for s, t in zip(selected, totals)]


def disparate_impact(selected_a, total_a, selected_b, total_b, threshold=0.8):
    """Lower selection rate divided by higher one, the difference in
    percentage points, and whether the four-fifths rule flags it."""
    ra, rb = selected_a / total_a, selected_b / total_b
    low, high = min(ra, rb), max(ra, rb)
    ratio = low / high if high > 0 else 1.0   # nobody selected in either group
    return ratio, (high - low) * 100, ratio < threshold


def main():
    print("=== Imbalance and class weights ===")
    counts = [900, 100]
    print("imbalance ratio:", imbalance_ratio(counts))
    w = class_weights(counts)
    print("weights:", [round(x, 4) for x in w],
          "| weighted totals:", [c * x for c, x in zip(counts, w)])
    w3 = class_weights([700, 200, 100])
    print("3 classes:", [round(x, 4) for x in w3])

    print("\n=== Stratified split keeps the ratio ===")
    print(stratified_counts([1600, 400], 0.75))

    rng = np.random.default_rng(0)
    y = np.array([1] * 50 + [0] * 950)          # 5% positives
    positives = []
    for _ in range(1000):
        val = rng.permutation(y)[:200]          # a random 20% validation set
        positives.append(val.sum())
    print("random split, positives in validation (expected 10): "
          f"min {min(positives)}, max {max(positives)}, "
          f"std {np.std(positives):.2f}")
    print("stratified split: always", round(50 * 0.2), "positives")

    print("\n=== Resampling a 900:100 training set ===")
    print("undersample to 1:1  ->", (100, 100))
    print("oversample to 1:1   ->", (900, 900), "(each positive repeated 9 times)")
    print("undersample to 2:1  ->", (200, 100))

    print("\n=== Fairness audit ===")
    rate_a, rate_b = selection_rates([120, 45], [200, 100])
    print("selection rates:", rate_a, rate_b)
    ratio, diff, flagged = disparate_impact(45, 100, 120, 200)
    print(f"ratio {ratio:.2f}, difference {diff:.0f} points, flagged: {flagged}")
    ratio, diff, flagged = disparate_impact(40, 100, 70, 100)
    print(f"70% vs 40%: ratio {ratio:.2f}, flagged: {flagged}")


if __name__ == "__main__":
    main()
