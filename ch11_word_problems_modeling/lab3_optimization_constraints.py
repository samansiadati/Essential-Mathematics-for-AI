"""Chapter 11, Lab 3: optimization, constraints and route planning.

Run:  python lab3_optimization_constraints.py
"""
import itertools
import math

import numpy as np


def fence_area(width, fence=100):
    """A rectangle against a wall: two sides of length `width` and one of length
    fence - 2 * width use all the fence.  Area A(w) = w (fence - 2 w)."""
    return width * (fence - 2 * width)


def vertex(a, b, c):
    """Vertex x = -b / (2a) of the parabola a x^2 + b x + c, and its value."""
    x = -b / (2 * a)
    return x, a * x ** 2 + b * x + c


def projectile(t, v0=20.0, h0=1.5, g=9.8):
    """Height h(t) = -g t^2 / 2 + v0 t + h0."""
    return -g * t ** 2 / 2 + v0 * t + h0


def best_purchase(budget, price_a, price_b, min_b):
    """Maximise the number of items a + b subject to price_a a + price_b b <= budget,
    b >= min_b, a and b whole numbers. Returns (a, b, cost) by checking every case."""
    best = None
    for b in range(min_b, budget // price_b + 1):
        a = (budget - price_b * b) // price_a
        if a >= 0 and (best is None or a + b > best[0] + best[1]):
            best = (a, b, price_a * a + price_b * b)
    return best


def tour_length(points, order):
    """Length of the closed route that visits `points` in `order` and returns."""
    return sum(math.dist(points[order[i]], points[order[(i + 1) % len(order)]]) for i in range(len(order)))


def best_tour(points):
    """Shortest closed route by trying every ordering that starts at point 0."""
    n = len(points)
    best = min(itertools.permutations(range(1, n)), key=lambda p: tour_length(points, (0,) + p))
    return (0,) + best, tour_length(points, (0,) + best)


def nearest_neighbour(points):
    """Greedy route: always go to the closest unvisited point."""
    left, order = set(range(1, len(points))), [0]
    while left:
        nxt = min(left, key=lambda j: math.dist(points[order[-1]], points[j]))
        order.append(nxt)
        left.remove(nxt)
    return tuple(order), tour_length(points, order)


def main():
    print("=== A quadratic model: the best fence ===")
    grid = np.linspace(0, 50, 5001)
    areas = [fence_area(w) for w in grid]
    w_best = float(grid[int(np.argmax(areas))])
    print("grid search: width", w_best, "area", max(areas))
    print("vertex of -2 w^2 + 100 w:", vertex(-2, 100, 0))

    print("\n=== Projectile: h(t) = -4.9 t^2 + 20 t + 1.5 ===")
    t_top, h_top = vertex(-4.9, 20, 1.5)
    t_land = (20 + math.sqrt(20 ** 2 + 4 * 4.9 * 1.5)) / 9.8
    print(f"highest at t = {t_top:.3f} s, height {h_top:.2f} m | lands at t = {t_land:.3f} s, h = {round(projectile(t_land), 6) + 0.0:.6f}")

    print("\n=== A budget constraint (an inequality, as in Chapter 9) ===")
    a, b, cost = best_purchase(100, 3, 5, 4)
    print(f"budget 100, pens 3, notebooks 5, at least 4 notebooks: {a} pens, {b} notebooks, cost {cost}, {a + b} items")

    print("\n=== Route planning: the number of routes explodes ===")
    for n in (5, 10, 15):
        print(f"{n} stops: {math.factorial(n - 1) // 2:,} different closed routes")
    rng = np.random.default_rng(3)
    pts = [tuple(p) for p in rng.uniform(0, 10, (8, 2))]
    order, length = best_tour(pts)
    nn_order, nn_length = nearest_neighbour(pts)
    print(f"8 points: best tour {length:.2f} (all {math.factorial(7) // 2:,} routes) | nearest neighbour {nn_length:.2f}"
          f" ({100 * (nn_length / length - 1):.1f}% longer)")


if __name__ == "__main__":
    main()
