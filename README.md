# Essential Mathematics for AI

Companion code, notebooks, and exercises for the book **_Essential Mathematics for AI_** by **Saman Siadati**.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

> The mathematics you need *before* machine learning starts to make sense: numbers, sets, and logic; arithmetic and fractions; ratios; basic algebra; functions and graphs; sequences and series; and mathematical modeling, each connected to real AI tasks and backed by runnable Python code.

---

## About the book

*Essential Mathematics for AI* is a new book, not a reprint of the author's 2021 title *Mathematical and Statistical Foundations of AI*. It reuses the spirit of that earlier work but is rewritten and extended, with longer chapters, many more worked examples, runnable code, and tiered exercises with answers.

**Scope.** This book focuses on the foundational mathematics that every AI practitioner should master first. It deliberately does **not** cover advanced algebra and geometry, calculus, linear algebra, probability, or statistics. Those topics are intended for separate, more advanced books.

**Who it is for**
- Beginners and career changers who want to rebuild their mathematical foundations for AI.
- Students who need a bridge between school mathematics and machine learning.
- Practitioners who want a quick, code-backed refresher.

## What is in this repository

| Folder | Contents |
|---|---|
| `notebooks/` | One Jupyter notebook (and a matching `.py` script) per chapter |
| `src/` | Small, reusable implementations used across chapters |
| `exercises/` | Starter code for the coding exercises |
| `solutions/` | Worked solutions (try the exercises first!) |
| `tests/` | Automated checks so that notebooks and solutions keep running |
| `data/` | Small datasets used in examples |

## Chapters

| # | Chapter | Status |
|---|---|---|
| 1 | Numbers, Sets, and Logic | Available |
| 2 | Arithmetic and Order of Operations | Available |
| 3 | Fractions, Decimals, and Percents | Planned |
| 4 | Ratios and Proportions | Planned |
| 5 | Basic Algebra and Equations | Planned |
| 6 | Functions and Graphs | Planned |
| 7 | Basic Algebraic Manipulations | Planned |
| 8 | Coordinate Systems and Graphs | Planned |
| 9 | Inequalities and Absolute Values | Planned |
| 10 | Sequences and Series | Planned |
| 11 | Word Problems and Mathematical Modeling | Planned |

The outline may change as the book develops.

Every chapter follows the same pattern: motivation, intuition, definitions, worked examples, an **AI connection**, a **code lab**, common pitfalls, a summary, and exercises at several levels (basic, applied, coding, challenge) with answers.

## Quick start

### Option 1: Run in the browser (no installation)

Open a notebook in Google Colab by replacing the placeholders in this link:

```
https://colab.research.google.com/github/<your-username>/Essential-Mathematics-for-AI/blob/main/notebooks/ch01_numbers_sets_logic.ipynb
```

### Option 2: Run locally

```bash
git clone https://github.com/<your-username>/Essential-Mathematics-for-AI.git
cd Essential-Mathematics-for-AI

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter lab
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate essential-math-ai
```

Run a chapter's lab as a plain script:

```bash
python notebooks/ch01_code_lab.py
```

## Repository layout

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── notebooks/
│   ├── ch01_numbers_sets_logic.ipynb
│   ├── ch01_code_lab.py
│   └── ch02_arithmetic_order_of_operations.ipynb
├── src/
├── exercises/
├── solutions/
├── tests/
├── data/
└── .github/workflows/ci.yml
```

## Requirements

Python 3.10 or newer, with:

```
numpy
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
4. Try the challenge problems to go deeper.

## Contributing

Found a typo, a wrong answer, or a better example? Contributions are welcome.

- Open an **issue** describing the problem (include the chapter and section).
- Or open a **pull request** with the fix. Please keep notebooks runnable from top to bottom.

## How to cite

If you find this book or code useful, you may cite it (appreciated but optional):

```bibtex
@book{siadati_essential_math_ai,
  author = {Siadati, Saman},
  title  = {Essential Mathematics for {AI}},
  year   = {2026},
  url    = {https://github.com/<your-username>/Essential-Mathematics-for-AI}
}
```

*(Add a DOI here once the book is archived, for example on Zenodo.)*

## License

- **Code** in this repository is released under the MIT License (see `LICENSE`).
- **Book text and figures**: see the book's preface for the author's terms. If you prefer a standard license for the text, consider Creative Commons Attribution 4.0 (CC BY 4.0).

## Author

**Saman Siadati**: AI Researcher.

---

*This book is provided to support learning and development in AI. If it helps you, consider starring the repository and sharing it with others.*
