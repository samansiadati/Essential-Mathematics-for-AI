"""Chapter 2, Lab 4: Arithmetic in AI code.

Run:  python lab4_ai_applications.py
"""
import math
import numpy as np


def neuron(w, x, b):
    """Weighted sum plus bias, then ReLU and sigmoid."""
    z = float(np.dot(w, x) + b)
    return z, max(0.0, z), 1 / (1 + math.exp(-z))


def mse(y, y_hat):
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    return float(np.mean((y - y_hat) ** 2))


def mae(y, y_hat):
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    return float(np.mean(np.abs(y - y_hat)))


def softmax_naive(x):
    e = np.exp(np.asarray(x, float))
    return e / e.sum()


def softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())          # largest exponent is now e**0 = 1
    return e / e.sum()


def naive_sum(xs):
    total = 0.0
    for v in xs:
        total += v
    return total


def kahan_sum(xs):
    """Compensated summation: tracks the rounding error of each addition."""
    total = comp = 0.0
    for v in xs:
        y = v - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return total


def main():
    print("=== One neuron ===")
    z, relu, sig = neuron([0.5, -1.2], [2.0, 3.0], 0.4)
    print(f"z = {z:.2f}, relu = {relu}, sigmoid = {sig:.4f}")

    print("\n=== Losses ===")
    y, y_hat = [3, -0.5, 2, 7], [2.5, 0, 2, 8]
    print("MSE =", mse(y, y_hat), "| MAE =", mae(y, y_hat))
    print("errors +2 and -2 sum to", 2 + (-2), "but MSE =", mse([2, -2], [0, 0]))

    print("\n=== Logs and softmax stability ===")
    print("0.1 ** 1000 =", 0.1 ** 1000, "| 1000 * ln(0.1) =",
          round(1000 * math.log(0.1), 2))
    with np.errstate(over="ignore", invalid="ignore"):
        print("naive softmax([1000, 1001]) =", softmax_naive([1000, 1001]))
    print("stable softmax([1000, 1001]) =", softmax([1000, 1001]))

    print("\n=== Batching and schedules ===")
    full, left = divmod(1000, 32)
    print(f"1000 examples, batch 32: {full} full batches, {left} left over")
    lr0, gamma = 0.1, 0.9
    print("learning rates:", [round(lr0 * gamma ** t, 4) for t in range(4)])

    print("\n=== Order of summation ===")
    print("(1e16 + 1) - 1e16 =", (1e16 + 1) - 1e16)
    print("(1e16 - 1e16) + 1 =", (1e16 - 1e16) + 1)
    xs = [0.1] * 1_000_000
    print("naive sum :", naive_sum(xs))
    print("kahan sum :", kahan_sum(xs))
    print("math.fsum :", math.fsum(xs))


if __name__ == "__main__":
    main()
