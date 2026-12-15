"""Chapter 8, Lab 1: Points, distances, and interpolation.

Run:  python lab1_points_distances.py     (also saves a figure in ./figures)
"""
import math
import pathlib
import numpy as np


def minkowski(p, q, order):
    """Minkowski distance of a given order between two points of any
    dimension: order 1 = Manhattan, 2 = Euclidean, inf = Chebyshev."""
    diffs = [abs(a - b) for a, b in zip(p, q)]
    if order == math.inf:
        return max(diffs)
    return sum(d ** order for d in diffs) ** (1 / order)


def midpoint(p, q):
    return tuple((a + b) / 2 for a, b in zip(p, q))


def lerp(p, q, t):
    """Point a fraction t of the way from p to q: (1 - t) p + t q."""
    return tuple((1 - t) * a + t * b for a, b in zip(p, q))


def divide_segment(p, q, m, n):
    """Point that divides the segment p -> q in the ratio m : n."""
    return lerp(p, q, m / (m + n))


def plot_unit_balls(out_dir=None):
    """Points at distance 1 from the origin for the L1, L2 and L-infinity
    distances."""
    import matplotlib.pyplot as plt
    t = np.linspace(0, 2 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], label="L1 (Manhattan)")
    ax.plot(np.cos(t), np.sin(t), label="L2 (Euclidean)")
    ax.plot([1, 1, -1, -1, 1], [1, -1, -1, 1, 1], label="L-infinity (Chebyshev)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("points at distance 1 from the origin")
    fig.tight_layout()
    if out_dir is not None:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "unit_balls.png", dpi=120)
        plt.close(fig)
    else:
        plt.show()


def main():
    p, q = (1, 2), (4, 6)
    print("=== Distances between (1, 2) and (4, 6) ===")
    print("Manhattan :", minkowski(p, q, 1))
    print("Euclidean :", minkowski(p, q, 2))
    print("Chebyshev :", minkowski(p, q, math.inf))
    print("same as math.dist:", math.dist(p, q))
    print("3-D example:", math.dist((1, 2, 3), (4, 6, 3)))

    print("\n=== Midpoint and interpolation ===")
    print("midpoint of (2,4) and (6,8)     :", midpoint((2, 4), (6, 8)))
    print("1/4 of the way (t = 0.25)       :", lerp((2, 4), (6, 8), 0.25))
    print("divides the segment 3 : 1       :", divide_segment((2, 4), (6, 8), 3, 1))
    print("t = 0 and t = 1 give the ends   :", lerp(p, q, 0), lerp(p, q, 1))

    print("\n=== Triangle inequality ===")
    a, b, c = (0, 0), (4, 0), (4, 3)
    ab, bc, ac = math.dist(a, b), math.dist(b, c), math.dist(a, c)
    print(f"|ac| = {ac} <= |ab| + |bc| = {ab + bc}:", ac <= ab + bc)


if __name__ == "__main__":
    main()
    plot_unit_balls(pathlib.Path(__file__).parent / "figures")
