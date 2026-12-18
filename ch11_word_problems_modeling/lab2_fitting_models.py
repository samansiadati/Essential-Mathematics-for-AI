"""Chapter 11, Lab 2: fitting, comparing and checking models.

Run:  python lab2_fitting_models.py
"""
import numpy as np


def fit_line(x, y):
    """Least-squares line y = m x + b from the closed form; returns (m, b, r2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    b = y.mean() - m * x.mean()
    return float(m), float(b), r_squared(y, m * x + b)


def r_squared(y, y_hat):
    """1 - (residual sum of squares) / (total sum of squares)."""
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    return float(1 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2))


def fit_exponential(x, y):
    """Fit y = a * g^x by a straight line through ln y; returns (a, g, r2 on y)."""
    x = np.asarray(x, float)
    slope, intercept = np.polyfit(x, np.log(y), 1)
    a, g = float(np.exp(intercept)), float(np.exp(slope))
    return a, g, r_squared(y, a * g ** x)


def main():
    rng = np.random.default_rng(1)
    t = np.arange(12)

    print("=== A linear business: R(t) = 5000 + 200 t plus noise ===")
    revenue = 5000 + 200 * t + rng.normal(0, 100, 12)
    m, b, r2 = fit_line(t, revenue)
    print(f"fitted slope {m:.1f} per month, intercept {b:.0f}, R^2 = {r2:.4f}")
    print("matches np.polyfit:", bool(np.allclose([m, b], np.polyfit(t, revenue, 1))))
    res = revenue - (m * t + b)
    print("residuals add up to", round(float(res.sum()), 6) + 0.0, "| largest |residual|", round(float(np.abs(res).max()), 1))
    print("prediction for month 12:", round(m * 12 + b), "| the model R(12) = 7400")

    print("\n=== An exponential business: U(t) = 1000 * 2^t plus noise ===")
    users = 1000 * 2.0 ** t * np.exp(rng.normal(0, 0.05, 12))
    m2, b2, r2_line = fit_line(t, users)
    a, g, r2_exp = fit_exponential(t, users)
    print(f"line: R^2 = {r2_line:.3f} | exponential: a = {a:.0f}, growth per month {g:.3f}, R^2 = {r2_exp:.4f}")
    print("month 12 forecast: line", round(m2 * 12 + b2), "| exponential", round(a * g ** 12), "| true model", 1000 * 2 ** 12)

    print("\n=== A line fitted to curved data looks fine, then fails outside the data ===")
    x = np.arange(1, 11)
    y = x ** 2
    m3, b3, r2_3 = fit_line(x, y)
    print(f"y = x^2 on 1..10: line R^2 = {r2_3:.3f}; at x = 20 the line says {m3 * 20 + b3:.0f}, the truth is {20 ** 2}")

    print("\n=== Sensitivity: how much does a 10% change in the slope matter? ===")
    for factor in (0.9, 1.0, 1.1):
        print(f"slope x {factor}: revenue at month 24 =", round((m * factor) * 24 + b))


if __name__ == "__main__":
    main()
