# Chapter 11: Word Problems and Mathematical Modeling

Code lab for Chapter 11 of the book. Python 3.10+ and NumPy.

| File | What it does |
|---|---|
| `lab1_word_problems.py` | Linear and piecewise cost models, motion (meeting, catch-up, round-trip average speed), work rates and drains, mixtures, successive percentages, break-even, two unknowns (Cramer's rule), all with exact `Fraction`s |
| `lab2_fitting_models.py` | Least-squares line from the closed form, R^2 and residuals, exponential fit through ln y, linear vs exponential data, extrapolation failure, sensitivity |
| `lab3_optimization_constraints.py` | Vertex of a parabola (fence, projectile), budget constraint by checking cases, number of routes, brute-force best tour vs nearest neighbour |
| `lab4_ai_modeling.py` | Regression by the normal equations, bigram language model, A/B test z statistic, training-cost (6ND) and server-rate models |
| `ch11_notebook.ipynb` | All four labs as a notebook |
| `exercises.py` | Coding exercises L1-L6 (fill in) |
| `solutions.py` | Worked solutions |

## Run

```bash
pip install numpy pytest
python lab1_word_problems.py
python lab2_fitting_models.py
python lab3_optimization_constraints.py
python lab4_ai_modeling.py
pytest ../tests/test_ch11.py -q      # from this folder; or `pytest tests/test_ch11.py` from the repo root
```

## Habit of the lab

Translate by hand, calculate by code, check by a second method: exact fractions for textbook problems, a grid search for a vertex, every route for a best tour, `np.linalg.lstsq` for the normal equations.
