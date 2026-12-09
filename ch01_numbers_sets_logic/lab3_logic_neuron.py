"""Chapter 1, Lab 3: Logic, truth tables, and a single neuron.

Run:  python lab3_logic_neuron.py
"""
import itertools
import numpy as np


def neuron(x, w, b):
    """Step neuron: 1 if w . x + b > 0, else 0."""
    return int(np.dot(w, x) + b > 0)


def main():
    print("p q | and or xor implies")
    for p, q in itertools.product([True, False], repeat=2):
        print(int(p), int(q), "|", int(p and q), int(p or q),
              int(p != q), int((not p) or q))

    print("Tautology p or not p:", all(p or (not p) for p in (True, False)))
    print("De Morgan holds:",
          all((not (p and q)) == ((not p) or (not q))
              for p, q in itertools.product([True, False], repeat=2)))

    inputs = list(itertools.product([0, 1], repeat=2))
    print("AND:", [neuron(x, (1, 1), -1.5) for x in inputs])
    print("OR: ", [neuron(x, (1, 1), -0.5) for x in inputs])
    print("NOT:", [neuron((x,), (-1,), 0.5) for x in (0, 1)])

    xor = [0, 1, 1, 0]
    grid = np.linspace(-3, 3, 61)
    found = [(w1, w2, b) for w1 in grid for w2 in grid for b in grid
             if [neuron(x, (w1, w2), b) for x in inputs] == xor]
    print("XOR solutions on a 61^3 grid:", len(found))


if __name__ == "__main__":
    main()
