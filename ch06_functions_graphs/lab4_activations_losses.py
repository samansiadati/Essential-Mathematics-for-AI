"""Chapter 6, Lab 4: Functions in AI: activations, losses, densities, depth.

Run:  python lab4_activations_losses.py
"""
import math
import numpy as np


def relu(x):
    return np.maximum(0, x)


def leaky_relu(x, slope=0.01):
    return np.where(x > 0, x, slope * x)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def cross_entropy(p):
    """Loss -ln(p) when the model gives probability p to the true class."""
    return -math.log(p)


def gaussian_pdf(x, mu=0.0, sigma=1.0):
    return math.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (sigma * math.sqrt(2 * math.pi))


def positional_encoding(pos, d_model):
    """Sinusoidal positional encoding of a position (d_model even)."""
    pe = []
    for i in range(d_model // 2):
        angle = pos / 10000 ** (2 * i / d_model)
        pe += [math.sin(angle), math.cos(angle)]
    return pe


def main():
    print("=== Activation functions at a few points ===")
    xs = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    print("x           ", xs)
    print("sigmoid     ", np.round(sigmoid(xs), 4))
    print("tanh        ", np.round(np.tanh(xs), 4))
    print("ReLU        ", relu(xs))
    print("leaky ReLU  ", leaky_relu(xs))

    print("\n=== Cross-entropy -ln(p) ===")
    for p in (0.9, 0.5, 0.1, 0.01):
        print(f"p = {p:<5} loss = {cross_entropy(p):.4f}")
    print("p -> 0 is an asymptote: the loss grows without bound.")

    print("\n=== Density is not probability ===")
    print("N(0, 1)   peak:", round(gaussian_pdf(0, 0, 1), 4))
    print("N(0, 0.1) peak:", round(gaussian_pdf(0, 0, 0.1), 4), "(a density above 1 is fine)")
    print("P(|x| < 1) for N(0,1) =", round(math.erf(1 / math.sqrt(2)), 4))

    print("\n=== Depth needs nonlinearity ===")
    w1, b1, w2, b2 = 2.0, 1.0, 3.0, -2.0
    two_linear = lambda x: w2 * (w1 * x + b1) + b2
    print("two linear layers equal one: 6x + 1 ->", two_linear(5), 6 * 5 + 1)
    print("XOR with two ReLU units: h1 = relu(a+b), h2 = relu(a+b-1), y = h1 - 2*h2")
    for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
        h1, h2 = relu(a + b), relu(a + b - 1)
        print(f"  ({a},{b}) -> {int(h1 - 2 * h2)}")

    print("\n=== Sinusoidal positional encoding (d = 4) ===")
    for pos in (0, 1, 2):
        print(f"pos {pos}:", np.round(positional_encoding(pos, 4), 4))

    print("\n=== Learning-rate decay curve ===")
    print([round(0.1 * 0.9 ** t, 4) for t in range(0, 11, 2)])


if __name__ == "__main__":
    main()
