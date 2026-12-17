"""Chapter 9, Lab 3: L1 and L2 losses, Huber, soft thresholding, clipping.

Run:  python lab3_losses_regularization.py
"""
import numpy as np


def mae(errors):
    return float(np.mean(np.abs(errors)))


def mse(errors):
    return float(np.mean(np.square(errors)))


def huber(e, delta=1.0):
    """Quadratic for small errors (|e| <= delta), linear beyond."""
    e = np.asarray(e, float)
    small = np.abs(e) <= delta
    return np.where(small, 0.5 * e ** 2, delta * (np.abs(e) - 0.5 * delta))


def soft_threshold(z, lam):
    """argmin_w 0.5 (w - z)^2 + lam |w|  =  sign(z) max(|z| - lam, 0)."""
    z = np.asarray(z, float)
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0) + 0.0   # + 0.0 turns -0.0 into 0.0


def ridge_shrink(z, lam):
    """argmin_w 0.5 (w - z)^2 + 0.5 lam w^2  =  z / (1 + lam)."""
    return np.asarray(z, float) / (1.0 + lam)


def clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def clip_by_norm(g, c):
    """Scale a gradient so that its length is at most c."""
    g = np.asarray(g, float)
    n = np.linalg.norm(g)
    return g if n <= c else g * (c / n)


def main():
    print("=== MAE, MSE and an outlier ===")
    errors = np.array([0.1, -0.2, 0.1, 8.0])
    print("MAE =", mae(errors), "| MSE =", round(mse(errors), 4), "| RMSE =", round(mse(errors) ** 0.5, 3))
    print("without the outlier: MAE =", round(mae(errors[:3]), 4), "| MSE =", round(mse(errors[:3]), 4))

    print("\n=== Huber loss (delta = 1) ===")
    for e in (0.5, 1.0, 3.0, -3.0):
        print(f"e = {e:>5}: squared {e ** 2:>5.2f} | absolute {abs(e):>4.1f} | Huber {float(huber(e)):.3f}")

    print("\n=== Mean versus median ===")
    data = np.array([1, 2, 3, 4, 100.0])
    grid = np.linspace(0, 100, 100001)
    l1 = np.abs(data[:, None] - grid).sum(0)
    l2 = ((data[:, None] - grid) ** 2).sum(0)
    print("mean =", data.mean(), "| median =", np.median(data))
    print("c minimizing sum |x - c| :", round(grid[l1.argmin()], 3))
    print("c minimizing sum (x-c)^2 :", round(grid[l2.argmin()], 3))
    print("sum |x - c| at c = 3 and 22:", np.abs(data - 3).sum(), np.abs(data - 22).sum())

    print("\n=== Soft thresholding (lasso) versus ridge shrinkage, lambda = 1 ===")
    zs = np.array([-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    print("z       :", zs)
    print("lasso   :", soft_threshold(zs, 1.0))
    print("ridge   :", np.round(ridge_shrink(zs, 1.0), 3))
    w = np.linspace(-5, 5, 100001)
    for z in (3.0, 0.5):
        obj = 0.5 * (w - z) ** 2 + 1.0 * np.abs(w)
        print(f"grid search for z = {z}: w* = {w[obj.argmin()]:.3f} | formula {float(soft_threshold(z, 1.0)):.3f}")

    print("\n=== Clipping ===")
    print("reward clipping to [-1, 1]:", clip(np.array([-5, -0.3, 0.8, 12.0]), -1, 1))
    g = np.array([3.0, 4.0])
    print("gradient (3, 4), norm 5, clipped to norm 1:", clip_by_norm(g, 1.0))
    print("a short gradient is unchanged:", clip_by_norm(np.array([0.3, 0.4]), 1.0))


if __name__ == "__main__":
    main()
