"""Chapter 6, Lab 3: Transformations, rates of change, and temperature.

Run:  python lab3_transformations_rates.py
"""
import math
import numpy as np


def transform(f, a=1.0, b=1.0, h=0.0, k=0.0):
    """g(x) = a * f(b * (x - h)) + k  (vertical scale, horizontal scale,
    horizontal shift, vertical shift; a < 0 reflects)."""
    return lambda x: a * f(b * (x - h)) + k


def average_rate(f, a, b):
    """Slope of the secant line between x = a and x = b."""
    return (f(b) - f(a)) / (b - a)


def slope_at(f, x, h=1e-6):
    """Slope at a point, estimated with a tiny symmetric interval."""
    return (f(x + h) - f(x - h)) / (2 * h)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def softmax_temperature(logits, T=1.0):
    z = np.asarray(logits, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()


def main():
    print("=== Transformations of x^2 ===")
    sq = lambda x: x ** 2
    g = transform(sq, h=2, k=3)
    print("(x-2)^2 + 3  at x = 0, 2, 4:", g(0), g(2), g(4), "-> vertex (2, 3)")
    g = transform(sq, a=-2, h=1, k=3)
    print("-2(x-1)^2 + 3 at x = 0, 1, 2:", g(0), g(1), g(2), "-> vertex (1, 3), opens down")
    print("roots of that parabola: 1 +/-", round(math.sqrt(1.5), 4))

    print("\n=== Average rate of change of x^2 ===")
    for a, b in ((1, 3), (1, 1.1), (1, 1.01), (1, 1.001)):
        print(f"[{a}, {b}] -> {average_rate(sq, a, b):.4f}")
    print("slope at 1 (tiny interval):", round(slope_at(sq, 1), 6))

    print("\n=== Slope of the sigmoid ===")
    for x in (0, 2, 4, 6):
        print(f"slope at {x}: {slope_at(sigmoid, x):.4f}")

    print("\n=== Steepness: sigmoid(k x) ===")
    for k in (0.5, 1, 4):
        print(f"k={k}: sigmoid(k*1) = {sigmoid(k * 1):.4f}")
    t = lambda x: math.tanh(x)
    ok = all(abs(t(x) - (2 * sigmoid(2 * x) - 1)) < 1e-12 for x in (-2, -0.5, 0, 1, 3))
    print("tanh(x) = 2*sigmoid(2x) - 1 :", ok)

    print("\n=== Softmax temperature ===")
    logits = [2, 1, 0]
    for T in (0.5, 1, 2):
        print(f"T={T}:", np.round(softmax_temperature(logits, T), 4))

    print("\n=== Standardization is a linear transformation ===")
    mu, sigma = 50, 10
    z = transform(lambda u: u, a=1 / sigma, k=-mu / sigma)   # (x - mu)/sigma
    print("z(42) =", round(z(42), 4), "| z(65) =", round(z(65), 4))


if __name__ == "__main__":
    main()
