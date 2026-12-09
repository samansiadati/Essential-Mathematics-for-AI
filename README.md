# Essential-Mathematics-for-AI

# Mathematical and Statistical Foundations of AI

Companion code, notebooks, and exercises for the book **_Mathematical and Statistical Foundations of AI_** by **Saman Siadati**.

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.15713364-blue)](https://doi.org/10.5281/zenodo.15713364)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

> A practical path from the basic ideas of mathematics to the tools behind modern machine learning: numbers and logic, algebra and geometry, calculus, linear algebra, probability, and statistics, with an explicit link to AI in every chapter.

---

## What is in this repository

| Folder | Contents |
|---|---|
| `notebooks/` | One Jupyter notebook (and matching `.py` script) per chapter, organized by book part |
| `src/` | Small, reusable from-scratch implementations used across chapters |
| `exercises/` | Starter code for the coding exercises |
| `solutions/` | Worked solutions (try the exercises first!) |
| `tests/` | Automated checks so that every notebook and solution keeps running |
| `data/` | Small datasets used in examples |

## Book outline and status

| Part | Topic | Chapters | Status |
|---|---|---|---|
| I | Mathematical Foundations | 1-11 | Ch. 1-2 available, rest in progress |
| II | Algebra, Geometry, and Trigonometry | 12-21 | Planned |
| III | Calculus | 22-27 | Planned |
| IV | Linear Algebra | 28-31 | Planned |
| V | Probability and Combinatorics | 32-36 | Planned |
| VI | Statistics | 37-41 | Planned |

Each chapter follows the same pattern: motivation, intuition, definitions and derivations, worked examples, a **code lab**, tiered exercises (basic, applied, coding, challenge), common pitfalls, and a summary.

## Quick start

### Option 1: Run in the browser (no installation)

Open any notebook in Google Colab by replacing the placeholders in this link:

```
https://colab.research.google.com/github/<your-username>/<repo-name>/blob/main/notebooks/part1_foundations/ch01_numbers_sets_logic.ipynb
```

### Option 2: Run locally

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# create an isolated environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter lab
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate math-for-ai
```

Run a chapter's lab as a plain script:

```bash
python notebooks/part1_foundations/ch01_code_lab.py
```

## Suggested repository layout

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── notebooks/
│   └── part1_foundations/
│       ├── ch01_numbers_sets_logic.ipynb
│       └── ch02_arithmetic_order_of_operations.ipynb
├── src/
├── exercises/
├── solutions/
├── tests/
├── data/
└── .github/workflows/ci.yml
```

## Requirements

Python 3.10 or newer, with these packages (a starting list; it will grow with later parts of the book):

```
numpy
scipy
sympy
pandas
matplotlib
jupyterlab
pytest
```

## How to use this material

1. Read the chapter in the book.
2. Run the matching notebook and **change the code**: modify inputs, break things, and see what happens.
3. Attempt the coding exercises in `exercises/` before looking at `solutions/`.
4. Use the challenge problems to go deeper.

## Contributing

Found a typo, a wrong answer, or a better example? Contributions are welcome.

- Open an **issue** describing the problem (include the chapter and page or section).
- Or open a **pull request** with the fix. Please keep notebooks runnable from top to bottom.

## How to cite

If you find this book or code useful, you may cite it (citation is appreciated but optional):

```bibtex
@book{siadati_math_stat_foundations_ai,
  author    = {Siadati, Saman},
  title     = {Mathematical and Statistical Foundations of {AI}},
  year      = {2021},
  doi       = {10.5281/zenodo.15713364},
  url       = {https://doi.org/10.5281/zenodo.15713364}
}
```

## License

- **Code** in this repository is released under the MIT License (see `LICENSE`).
- **Book text and figures** may be freely copied and shared for learning purposes; please see the book's preface for the author's terms. If you prefer a standard license for the text, consider Creative Commons Attribution 4.0 (CC BY 4.0).

## Author

**Saman Siadati**: mathematician (B.Sc. Applied Mathematics), statistical data analyst, and data scientist.

---

*This book is provided freely to support learning and development in AI. If it helps you, consider starring the repository and sharing it with others.*
