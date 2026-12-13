"""Chapter 6, Lab 1: Functions, domains, composition, and inverses.

Run:  python lab1_functions.py
"""
import math


def is_function(pairs):
    """A relation (set of (x, y) pairs) is a function if every x has
    exactly one y."""
    seen = {}
    for x, y in pairs:
        if x in seen and seen[x] != y:
            return False
        seen[x] = y
    return True


def compose(*fs):
    """compose(f, g, h)(x) = f(g(h(x))): the rightmost function acts first."""
    def composed(x):
        for f in reversed(fs):
            x = f(x)
        return x
    return composed


def in_domain(f, x):
    """True if f(x) can be evaluated (no ValueError or ZeroDivisionError)."""
    try:
        f(x)
        return True
    except (ValueError, ZeroDivisionError):
        return False


def is_even(f, xs, tol=1e-12):
    return all(abs(f(-x) - f(x)) < tol for x in xs)


def is_odd(f, xs, tol=1e-12):
    return all(abs(f(-x) + f(x)) < tol for x in xs)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    return math.log(p / (1 - p))


def main():
    print("=== Relations and the vertical line test ===")
    circle_pts = [(0, 1), (0, -1), (1, 0)]            # points on x^2 + y^2 = 1
    parabola_pts = [(x, x * x) for x in (-2, -1, 0, 1, 2)]
    print("points of the circle  :", is_function(circle_pts))
    print("points of y = x^2     :", is_function(parabola_pts))

    print("\n=== Domains in code ===")
    tests = {"sqrt(x-2)": lambda x: math.sqrt(x - 2),
             "1/(x-3)": lambda x: 1 / (x - 3),
             "log(x+1)": lambda x: math.log(x + 1)}
    for name, f in tests.items():
        bad = [x for x in (-2, 0, 2, 3) if not in_domain(f, x)]
        print(f"{name:<10} undefined at x in {bad}")

    print("\n=== Composition: order matters ===")
    f = lambda x: 2 * x + 1
    g = lambda x: x ** 2
    print("f(g(2)) =", compose(f, g)(2), "| g(f(2)) =", compose(g, f)(2))
    lin1, lin2 = (lambda x: 2 * x + 1), (lambda x: 3 * x - 2)
    print("two linear layers: 3(2x+1)-2 vs 6x+1 at x=5:",
          compose(lin2, lin1)(5), 6 * 5 + 1)

    print("\n=== Inverse functions ===")
    h = lambda x: 2 * x + 3
    h_inv = lambda y: (y - 3) / 2
    print("h_inv(h(7)) =", h_inv(h(7)), "| h(h_inv(7)) =", h(h_inv(7)))
    print("logit(sigmoid(1.3)) =", round(logit(sigmoid(1.3)), 10))
    print("log(exp(2.5)) =", round(math.log(math.exp(2.5)), 10))
    print("x^2 is not one-to-one: (-2)^2 == 2^2 ->", (-2) ** 2 == 2 ** 2)

    print("\n=== Symmetry ===")
    xs = [0.5, 1, 2, 3]
    print("x^2 even:", is_even(g, xs), "| x^3 odd:", is_odd(lambda x: x ** 3, xs))
    print("tanh odd:", is_odd(math.tanh, xs))
    print("sigmoid(-x) = 1 - sigmoid(x):",
          all(abs(sigmoid(-x) - (1 - sigmoid(x))) < 1e-12 for x in xs))


if __name__ == "__main__":
    main()
