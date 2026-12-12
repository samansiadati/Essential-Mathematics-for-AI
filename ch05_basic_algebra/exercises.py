"""Chapter 4: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_combine_ratios(ab, bc):
    """L1: combine A:B and B:C into A:B:C in lowest terms.
    Example: ((2, 3), (4, 5)) -> (8, 12, 15)."""
    raise NotImplementedError


def l2_posterior_probability(prior, sensitivity, specificity):
    """L2: probability of being truly positive after a positive test, using
    odds: posterior odds = prior odds x likelihood ratio.
    Example: (0.01, 0.9, 0.95) -> about 0.1538."""
    raise NotImplementedError


def l3_letterbox(width, height, target):
    """L3: scale the image so its longer side equals `target`, then pad to a
    target x target square. Return
    (new_w, new_h, pad_top, pad_bottom, pad_left, pad_right).
    Example: (1920, 1080, 224) -> (224, 126, 49, 49, 0, 0). If the padding
    is odd, put the extra row/column at the bottom/right."""
    raise NotImplementedError


def l4_class_weights(counts):
    """L4: weights inversely proportional to class frequency,
    w_c = N / (K * n_c). Check that every class gets total weight N / K."""
    raise NotImplementedError


def l5_stratified_counts(counts, train_fraction):
    """L5: per-class (train_counts, validation_counts) that keep the class
    ratio, rounding the training count of each class to the nearest integer.
    Example: ([1600, 400], 0.75) -> ([1200, 300], [400, 100])."""
    raise NotImplementedError


def l6_disparate_impact(selected_a, total_a, selected_b, total_b,
                        threshold=0.8):
    """L6 (challenge): return (ratio, difference_in_points, flagged), where
    ratio = lower selection rate / higher selection rate, the difference is
    in percentage points, and flagged is True if ratio < threshold. Decide
    what to return when neither group is selected at all, and justify it
    in a comment. Raise ValueError if a group is empty."""
    raise NotImplementedError
