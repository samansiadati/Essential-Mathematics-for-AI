"""Chapter 1, Lab 4: Preprocessing and evaluation with sets.

Run:  python lab4_preprocessing.py
"""
import numpy as np


def main():
    pixels = np.array([0, 51, 102, 255], dtype=np.uint8)
    print("normalized:", pixels / 255)

    labels = ["cat", "dog", "bird"]
    print("one-hot encoding:")
    print(np.eye(len(labels), dtype=int))

    flagged, truly_positive = set(range(8)), set(range(2, 12))
    hits = flagged & truly_positive
    print("precision", len(hits) / len(flagged),
          "recall", len(hits) / len(truly_positive))


if __name__ == "__main__":
    main()
