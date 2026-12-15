"""Chapter 8, Lab 4: Geometry in AI: neighbors, boundaries, mixup, dimensions.

Run:  python lab4_geometry_in_ai.py
"""
import math
import numpy as np


def nearest(query, points, scale=None):
    """Index of the nearest point (Euclidean), optionally after dividing
    every coordinate by a per-feature scale."""
    q, P = np.asarray(query, float), np.asarray(points, float)
    if scale is not None:
        q, P = q / scale, P / np.asarray(scale, float)
    return int(np.argmin(np.linalg.norm(P - q, axis=1)))


def knn_predict(x, X, y, k=3):
    d = np.linalg.norm(np.asarray(X, float) - np.asarray(x, float), axis=1)
    labels = np.asarray(y)[np.argsort(d)[:k]]
    values, counts = np.unique(labels, return_counts=True)
    return values[np.argmax(counts)]


def boundary_distance(w, b, x):
    """Signed distance from x to the hyperplane w.x + b = 0."""
    w = np.asarray(w, float)
    return float((w @ np.asarray(x, float) + b) / np.linalg.norm(w))


def mixup(x1, y1, x2, y2, lam):
    """Convex combination of two examples and of their labels."""
    return lam * np.asarray(x1, float) + (1 - lam) * np.asarray(x2, float), \
        lam * np.asarray(y1, float) + (1 - lam) * np.asarray(y2, float)


def distance_contrast(d, n=1000, seed=0):
    """(max - min) / min of the distances from a random query to n random
    points in the unit cube of dimension d."""
    rng = np.random.default_rng(seed)
    X, q = rng.random((n, d)), rng.random(d)
    dist = np.linalg.norm(X - q, axis=1)
    return float((dist.max() - dist.min()) / dist.min())


def main():
    print("=== Scaling changes who is nearest ===")
    people = [(180, 50100), (170, 52000)]            # (height cm, income $)
    query = (170, 50000)
    print("raw features        : nearest is index", nearest(query, people))
    print("standardized scales : nearest is index", nearest(query, people, scale=(10, 10000)))
    print("raw distances   :", [round(math.dist(query, p), 1) for p in people])
    print("scaled distances:", [round(math.dist((query[0] / 10, query[1] / 10000),
                                                  (p[0] / 10, p[1] / 10000)), 3) for p in people])

    print("\n=== k-nearest neighbors on a toy set ===")
    X = [(1, 1), (1.5, 2), (2, 1), (6, 6), (7, 7), (6.5, 5.5)]
    y = ["A", "A", "A", "B", "B", "B"]
    for q in ((2, 2), (6, 6.5), (4, 4)):
        print(q, "->", knn_predict(q, X, y, k=3))

    print("\n=== Distance to a decision boundary ===")
    w, b = (1, 2), -4                                # boundary x1 + 2 x2 = 4
    for pt in ((3, 2), (0, 0), (2, 1)):
        print(f"point {pt}: signed distance {boundary_distance(w, b, pt):+.4f}")

    print("\n=== Mixup: interpolating two examples ===")
    xm, ym = mixup((1, 2), (1, 0), (5, 0), (0, 1), lam=0.7)
    print("mixed input:", xm, "| mixed label:", ym)

    print("\n=== Distances in high dimensions ===")
    for d in (2, 10, 100, 1000):
        print(f"dimension {d:>4}: relative contrast (max-min)/min = {distance_contrast(d):.3f}")

    print("\n=== Projecting onto a direction ===")
    u = np.array([1, 1]) / math.sqrt(2)
    print("coordinate of (3, 5) along (1,1)/sqrt2:", round(float(np.array([3, 5]) @ u), 4))


if __name__ == "__main__":
    main()
