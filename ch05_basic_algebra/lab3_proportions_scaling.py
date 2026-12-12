"""Chapter 4, Lab 3: Proportions, scaling, units, and rules of thumb.

Run:  python lab3_proportions_scaling.py
"""
import math


def solve_proportion(a=None, b=None, c=None, d=None):
    """Solve a/b = c/d for the one argument that is None."""
    missing = [n for n, v in zip("abcd", (a, b, c, d)) if v is None]
    if len(missing) != 1:
        raise ValueError("exactly one of a, b, c, d must be None")
    m = missing[0]
    if m == "a":
        return b * c / d
    if m == "b":
        return a * d / c
    if m == "c":
        return a * d / b
    return b * c / a


def resize_keep_aspect(width, height, new_width=None, new_height=None):
    if new_width is not None:
        return new_width, round(height * new_width / width)
    return round(width * new_height / height), new_height


def letterbox(width, height, target):
    """Scale so the longer side equals `target`, then pad to a square.
    Returns (new_w, new_h, pad_top, pad_bottom, pad_left, pad_right)."""
    scale = target / max(width, height)
    new_w, new_h = round(width * scale), round(height * scale)
    pad_h, pad_w = target - new_h, target - new_w
    return (new_w, new_h, pad_h // 2, pad_h - pad_h // 2,
            pad_w // 2, pad_w - pad_w // 2)


def to_decibels(power_ratio):
    return 10 * math.log10(power_ratio)


def from_decibels(db):
    return 10 ** (db / 10)


def main():
    print("=== Solving proportions ===")
    print("4/5 = x/10  ->", solve_proportion(a=4, b=5, d=10))
    print("5/x = 10/12 ->", solve_proportion(a=5, c=10, d=12))
    print("80/100 = x/500 ->", solve_proportion(a=80, b=100, d=500))

    print("\n=== Direct and inverse proportion ===")
    k = 12 / 4
    print("direct: k =", k, "-> y(10) =", k * 10)
    k = 6 * 4
    print("inverse: k =", k, "-> y(8) =", k / 8)
    print("24 GPU-hours on 6 and 8 GPUs:", 24 / 6, 24 / 8, "hours")

    print("\n=== Aspect ratio ===")
    print("300x200 -> width 150:", resize_keep_aspect(300, 200, new_width=150))
    print("1920x1080 -> width 640:", resize_keep_aspect(1920, 1080, new_width=640))
    print("4000x3000 -> height 600:", resize_keep_aspect(4000, 3000, new_height=600))
    print("letterbox 1920x1080 -> 224:", letterbox(1920, 1080, 224))
    print("letterbox 1080x1920 -> 224:", letterbox(1080, 1920, 224))

    print("\n=== Units (dimensional analysis) ===")
    print("13e9 params x 2 bytes =", 13e9 * 2 / 1e9, "GB")
    print("350,000 tokens at $2 per million = $", 350_000 * 2 / 1e6)

    print("\n=== Rules of thumb (heuristics, not laws) ===")
    print("linear lr scaling, 0.1 at 256 -> 1024:", 0.1 * 1024 / 256)
    print("sqrt   lr scaling, 0.1 at 256 -> 1024:", 0.1 * math.sqrt(1024 / 256))
    for params in (3e9, 7e9):
        print(f"{params:.0e} params x 20 tokens = {params * 20:.1e} tokens")

    print("\n=== Decibels ===")
    for ratio in (0.5, 1, 2, 10, 100, 1000):
        print(f"ratio {ratio:>6} -> {to_decibels(ratio):6.2f} dB")
    print("13 dB ->", round(from_decibels(13), 2), "x")


if __name__ == "__main__":
    main()
