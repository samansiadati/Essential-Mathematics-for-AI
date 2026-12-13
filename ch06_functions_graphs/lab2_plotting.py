"""Chapter 6, Lab 2: Plotting functions with Matplotlib.

Run:  python lab2_plotting.py          (saves PNG files into ./figures)
In a notebook call main() to display the figures inline.
"""
import pathlib
import numpy as np
import matplotlib.pyplot as plt


def finish(fig, name, out_dir):
    fig.tight_layout()
    if out_dir is not None:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.png", dpi=120)
        plt.close(fig)
    else:
        plt.show()


def gallery(out_dir=None):
    x = np.linspace(-3, 3, 400)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    panels = [("linear 2x + 1", lambda t: 2 * t + 1, x),
              ("quadratic x^2 - 4x + 3", lambda t: t ** 2 - 4 * t + 3, np.linspace(-1, 5, 400)),
              ("exponential 2^x", lambda t: 2.0 ** t, x),
              ("logarithm log2(x)", np.log2, np.linspace(0.05, 8, 400)),
              ("sine", np.sin, np.linspace(-2 * np.pi, 2 * np.pi, 400)),
              ("reciprocal 1/x", lambda t: 1 / t, np.concatenate([np.linspace(-3, -0.2, 200), np.linspace(0.2, 3, 200)]))]
    for ax, (title, f, xs) in zip(axes.ravel(), panels):
        if title.startswith("reciprocal"):          # do not join the two branches
            ax.plot(xs[xs < 0], f(xs[xs < 0]), "b")
            ax.plot(xs[xs > 0], f(xs[xs > 0]), "b")
            ax.set_ylim(-6, 6)
        else:
            ax.plot(xs, f(xs), "b")
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    finish(fig, "gallery", out_dir)


def transformations(out_dir=None):
    x = np.linspace(-4, 6, 400)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, x ** 2, label="$x^2$")
    ax.plot(x, (x - 2) ** 2 + 3, label="$(x-2)^2 + 3$")
    ax.plot(x, 0.5 * x ** 2, label="$0.5\\,x^2$")
    ax.plot(x, -x ** 2, label="$-x^2$")
    ax.set_ylim(-12, 25)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("shifts, scaling, and reflection")
    finish(fig, "transformations", out_dir)


def inverse_pair(out_dir=None):
    x = np.linspace(-3, 3, 200)
    t = np.linspace(0.05, 8, 200)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(x, 2.0 ** x, label="$2^x$")
    ax.plot(t, np.log2(t), label="$\\log_2 x$")
    ax.plot([-3, 8], [-3, 8], "k--", lw=0.8, label="$y = x$")
    ax.set_xlim(-3, 8)
    ax.set_ylim(-3, 8)
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("an inverse pair mirrors across y = x")
    finish(fig, "inverse_pair", out_dir)


def activations(out_dir=None):
    x = np.linspace(-6, 6, 400)
    sig = 1 / (1 + np.exp(-x))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(x, sig, label="sigmoid")
    ax.plot(x, np.tanh(x), label="tanh")
    ax.plot(x, np.maximum(0, x), label="ReLU")
    ax.plot(x, np.where(x > 0, x, 0.1 * x), "--", label="leaky ReLU (0.1)")
    ax.set_ylim(-1.5, 3)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("activation functions")
    finish(fig, "activations", out_dir)


def main(out_dir=None):
    gallery(out_dir)
    transformations(out_dir)
    inverse_pair(out_dir)
    activations(out_dir)
    if out_dir is not None:
        print("saved 4 figures to", pathlib.Path(out_dir).resolve())


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main(pathlib.Path(__file__).parent / "figures")
