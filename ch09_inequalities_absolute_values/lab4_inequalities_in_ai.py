"""Chapter 9, Lab 4: Inequalities in AI: margins, means, intervals, stopping.

Run:  python lab4_inequalities_in_ai.py
"""
import math
import numpy as np


def margins(w, b, X, y):
    """y_i (w . x_i + b) for every point: >= 1 satisfies the SVM constraint."""
    return np.asarray(y, float) * (np.asarray(X, float) @ np.asarray(w, float) + b)


def margin_width(w):
    """Distance between the two margin lines w.x + b = +1 and -1."""
    return 2 / float(np.linalg.norm(w))


def means(a, b):
    """Harmonic, geometric and arithmetic mean of two positive numbers."""
    return 2 * a * b / (a + b), math.sqrt(a * b), (a + b) / 2


def in_interval(estimate, margin, truth):
    """|truth - estimate| <= margin, the same as estimate - margin <= truth
    <= estimate + margin."""
    return abs(truth - estimate) <= margin


def should_stop(losses, tol=1e-3, patience=3):
    """Stop when the loss has changed by less than tol for `patience` steps."""
    if len(losses) <= patience:
        return False
    recent = losses[-(patience + 1):]
    return all(abs(a - b) < tol for a, b in zip(recent, recent[1:]))


def main():
    print("=== SVM margin constraints y (w.x + b) >= 1 ===")
    X = [(3, 2), (1, 1), (2, 1.5), (4, 1)]
    y = [+1, -1, +1, +1]
    w, b = (1, 1), -3
    for xi, yi, m in zip(X, y, margins(w, b, X, y)):
        print(f"point {xi}, label {yi:+d}: margin value {m:.2f}",
              "ok" if m >= 1 else "VIOLATES")
    print("margin width 2/|w| for w = (1, 1):", round(margin_width(w), 4))
    print("margin width for w = (2, 2)     :", round(margin_width((2, 2)), 4), "(larger |w| -> narrower margin)")

    print("\n=== HM <= GM <= AM (the F1 score is a harmonic mean) ===")
    p, r = 0.8, 2 / 3
    hm, gm, am = means(p, r)
    print(f"precision {p}, recall {r:.4f}: F1 (HM) = {hm:.4f} <= GM = {gm:.4f} <= AM = {am:.4f}")
    print("equal values give equal means:", means(0.5, 0.5))
    print("unbalanced: precision 0.99, recall 0.01 -> F1 =", round(means(0.99, 0.01)[0], 4), "but AM =", means(0.99, 0.01)[2])

    print("\n=== Intervals as |truth - estimate| <= margin ===")
    est, margin = 0.82, 0.03
    print(f"[{est - margin:.2f}, {est + margin:.2f}] contains 0.80:", in_interval(est, margin, 0.80),
          "| contains 0.86:", in_interval(est, margin, 0.86))

    print("\n=== Early stopping on a loss curve ===")
    losses = [1.0, 0.5, 0.25, 0.126, 0.0635, 0.0634, 0.06345, 0.0634]
    for t in range(1, len(losses) + 1):
        if should_stop(losses[:t]):
            print("stop after", t, "epochs; last losses", losses[t - 4:t])
            break

    print("\n=== Cosine similarity lies in [-1, 1] ===")
    a, c = np.array([1.0, 2.0]), np.array([-2.0, -4.0])
    for u, v in ((a, a), (a, c), (a, np.array([2.0, -1.0]))):
        print(u, v, "->", round(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))), 4))


if __name__ == "__main__":
    main()
