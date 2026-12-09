"""Chapter 1, Lab 2: Sets.

Run:  python lab2_sets.py
"""
import itertools


def jaccard(a, b):
    """Jaccard similarity |A & B| / |A | B| (1.0 for two empty sets)."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def power_set(s):
    """All subsets of s, as a list of sets."""
    s = list(s)
    return [set(c) for r in range(len(s) + 1)
            for c in itertools.combinations(s, r)]


def main():
    A, B = {1, 2, 3, 4}, {3, 4, 5}
    U = set(range(1, 7))
    print("union", A | B, "| intersection", A & B)
    print("A-B", A - B, "| B-A", B - A, "| complement of A", U - A)
    print("De Morgan holds:", U - (A | B) == (U - A) & (U - B))

    alice = {"action", "comedy", "drama"}
    bob = {"comedy", "drama", "thriller", "romance"}
    print("Jaccard(alice, bob) =", jaccard(alice, bob))

    print("|P({a,b,c})| =", len(power_set({"a", "b", "c"})))
    print("Cartesian product:",
          list(itertools.product([1, 2, 3], ["a", "b"])))
    print("2**20 =", 2**20, "| 2**40 =", 2**40)


if __name__ == "__main__":
    main()
