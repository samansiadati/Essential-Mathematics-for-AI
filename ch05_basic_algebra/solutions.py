"""Chapter 4: solutions to the coding exercises (L1-L6)."""
from math import gcd
from functools import reduce


def _lcm(a, b):
    return a * b // gcd(a, b)


def l1_combine_ratios(ab, bc):
    (a, b1), (b2, c) = ab, bc
    m = _lcm(b1, b2)                       # make the shared term B agree
    terms = (a * (m // b1), m, c * (m // b2))
    g = reduce(gcd, terms)
    return tuple(t // g for t in terms)


def l2_posterior_probability(prior, sensitivity, specificity):
    prior_odds = prior / (1 - prior)
    lr_positive = sensitivity / (1 - specificity)
    posterior_odds = prior_odds * lr_positive      # evidence multiplies odds
    return posterior_odds / (1 + posterior_odds)


def l3_letterbox(width, height, target):
    scale = target / max(width, height)
    new_w, new_h = round(width * scale), round(height * scale)
    pad_h, pad_w = target - new_h, target - new_w
    return (new_w, new_h, pad_h // 2, pad_h - pad_h // 2,
            pad_w // 2, pad_w - pad_w // 2)


def l4_class_weights(counts):
    n, k = sum(counts), len(counts)
    return [n / (k * c) for c in counts]


def l5_stratified_counts(counts, train_fraction):
    train = [round(c * train_fraction) for c in counts]
    return train, [c - t for c, t in zip(counts, train)]


def l6_disparate_impact(selected_a, total_a, selected_b, total_b,
                        threshold=0.8):
    if total_a <= 0 or total_b <= 0:
        raise ValueError("each group must contain at least one person")
    ra, rb = selected_a / total_a, selected_b / total_b
    low, high = min(ra, rb), max(ra, rb)
    # If nobody is selected in either group the rates are equal, so we
    # report a ratio of 1.0 (no disparity) instead of dividing by zero.
    ratio = low / high if high > 0 else 1.0
    return ratio, (high - low) * 100, ratio < threshold


if __name__ == "__main__":
    print(l1_combine_ratios((2, 3), (4, 5)))
    print(round(l2_posterior_probability(0.01, 0.9, 0.95), 4))
    print(l3_letterbox(1920, 1080, 224), l3_letterbox(1080, 1920, 224))
    print([round(w, 4) for w in l4_class_weights([700, 200, 100])])
    print(l5_stratified_counts([1600, 400], 0.75))
    print(l6_disparate_impact(45, 100, 120, 200))
