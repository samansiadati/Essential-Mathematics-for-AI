"""Chapter 10, Lab 3: sequences and series in AI (returns, learning rates,
momentum averages, gradient descent, positional encodings).

Run:  python lab3_ai_sequences.py
"""
import math

import numpy as np


def discounted_return(rewards, gamma):
    """G = r_0 + gamma r_1 + gamma^2 r_2 + ..."""
    return sum(r * gamma ** t for t, r in enumerate(rewards))


def constant_reward_value(r, gamma):
    """Infinite geometric series r / (1 - gamma)."""
    return r / (1 - gamma)


def effective_horizon(gamma, coverage=0.95):
    """Smallest N with 1 - gamma^N >= coverage: the first N rewards carry that
    share of the total value of a constant reward."""
    n = max(1, math.ceil(math.log(1 - coverage) / math.log(gamma)))
    while 1 - gamma ** n < coverage:
        n += 1
    while n > 1 and 1 - gamma ** (n - 1) >= coverage:
        n -= 1
    return n


def step_decay(eta0, drop, every, t):
    return eta0 * drop ** (t // every)


def exp_decay(eta0, gamma, t):
    return eta0 * gamma ** t


def warmup(eta_max, warmup_steps, t):
    """Linear warm-up: an arithmetic sequence, then constant."""
    return eta_max * min(1.0, (t + 1) / warmup_steps)


def gd_quadratic(lam, eta, w0=1.0, steps=10):
    """Gradient descent on f(w) = lam w^2 / 2:  w_(t+1) = (1 - eta lam) w_t."""
    ws = [w0]
    for _ in range(steps):
        ws.append(ws[-1] - eta * lam * ws[-1])
    return ws


def steps_to_tolerance(lam, eta, w0=1.0, tol=1e-6, max_steps=10 ** 6):
    """Smallest t with |w_t| < tol, or None if gradient descent never gets there."""
    r = 1 - eta * lam
    w = abs(w0)
    for t in range(max_steps + 1):
        if w < tol:
            return t
        w *= abs(r)
        if abs(r) >= 1:
            return None
    return None


def ema(xs, beta=0.9, bias_correction=True):
    """m_t = beta m_(t-1) + (1 - beta) x_t, optionally divided by 1 - beta^t."""
    m, out = 0.0, []
    for t, x in enumerate(xs, start=1):
        m = beta * m + (1 - beta) * x
        out.append(m / (1 - beta ** t) if bias_correction else m)
    return np.array(out)


def pe_frequencies(d_model, base=10000.0):
    """Frequencies base^(-2i/d) of the sinusoidal positional encoding: a
    geometric sequence with ratio base^(-2/d)."""
    return base ** (-2 * np.arange(d_model // 2) / d_model)


def sinusoidal_pe(n_pos, d_model, base=10000.0):
    pos = np.arange(n_pos)[:, None]
    w = pe_frequencies(d_model, base)[None, :]
    pe = np.zeros((n_pos, d_model))
    pe[:, 0::2] = np.sin(pos * w)
    pe[:, 1::2] = np.cos(pos * w)
    return pe


def main():
    print("=== Discounted return (reinforcement learning) ===")
    print("rewards [1, 0, 0, 5], gamma = 0.9:", round(discounted_return([1, 0, 0, 5], 0.9), 4))
    for g in (0.9, 0.99):
        print(f"gamma = {g}: constant reward 1 is worth {constant_reward_value(1, g):.1f}"
              f" | 95% of it comes from the first {effective_horizon(g, 0.95)} steps"
              f" | 1/(1-gamma) = {1 / (1 - g):.0f}")
    print("gamma = 0.9: share of the value in the first 10 steps:", round(1 - 0.9 ** 10, 4))

    print("\n=== Learning-rate schedules ===")
    print("exponential decay 0.1 * 0.9^t, t = 0, 10, 20:", [round(exp_decay(0.1, 0.9, t), 5) for t in (0, 10, 20)])
    print("step decay (halve every 10 epochs), t = 0, 9, 10, 25:", [step_decay(0.1, 0.5, 10, t) for t in (0, 9, 10, 25)])
    print("warm-up to 0.001 in 5 steps:", [round(warmup(0.001, 5, t), 6) for t in range(7)])
    print("total step length of 0.1 * 0.9^t over 1000 steps:", round(sum(exp_decay(0.1, 0.9, t) for t in range(1000)), 6),
          "(the series sums to 1.0)")

    print("\n=== Robbins-Monro conditions: sum(alpha) infinite, sum(alpha^2) finite ===")
    t = np.arange(1, 10 ** 6 + 1, dtype=float)
    for name, a in (("1/t", 1 / t), ("1/sqrt(t)", 1 / np.sqrt(t)), ("0.9^t", 0.9 ** t)):
        print(f"alpha_t = {name:<10}: sum alpha = {a.sum():12.4f} | sum alpha^2 = {(a ** 2).sum():10.4f}")

    print("\n=== Gradient descent on f(w) = lam w^2 / 2 is a geometric sequence ===")
    lam = 2.0
    for eta in (0.1, 0.5, 0.9, 1.0, 1.1):
        r = 1 - eta * lam
        ws = gd_quadratic(lam, eta, 1.0, 5)
        print(f"eta = {eta:<4} ratio r = {r:+.2f} | w_0..w_5 =", np.round(ws, 4),
              "| converges:", abs(r) < 1, "| steps to 1e-6:", steps_to_tolerance(lam, eta))

    print("\n=== Exponential moving average (momentum) ===")
    print("raw      :", np.round(ema([1] * 5, 0.9, bias_correction=False), 4))
    print("corrected:", np.round(ema([1] * 5, 0.9), 4))
    print("weight of the latest 10 values:", round(1 - 0.9 ** 10, 4), "| 1/(1-beta) =", round(1 / (1 - 0.9), 1))

    print("\n=== Positional encoding: a geometric sequence of frequencies ===")
    w = pe_frequencies(8)
    print("frequencies (d = 8):", w, "| ratios:", np.round(w[1:] / w[:-1], 4))
    print("wavelengths 2*pi/w :", [round(float(v), 2) for v in 2 * np.pi / w])
    pe = sinusoidal_pe(4, 8)
    print("row for position 0:", pe[0])
    print("all entries in [-1, 1]:", bool(np.all(np.abs(sinusoidal_pe(100, 64)) <= 1)))

    print("\n=== A full binary tree: levels form a geometric sequence ===")
    for depth in (9, 19):
        print(f"depth {depth}: {2 ** depth} leaves, {2 ** (depth + 1) - 1} nodes in total")


if __name__ == "__main__":
    main()
