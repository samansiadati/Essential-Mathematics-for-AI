# Chapter 10: Sequences and Series

Code lab for Chapter 10 of the book. Python 3.10+ and NumPy.

| File | What it does |
|---|---|
| `lab1_sequences.py` | Explicit vs recursive sequences, arithmetic and geometric terms and sums (exact `Fraction`s), sigma sums, classification, Fibonacci and a limit with an `\|a_n - L\| < eps` tolerance |
| `lab2_series_convergence.py` | Partial sums, geometric series, repeating decimals as fractions, terms needed for a tolerance, harmonic and p-series, alternating series, series for e, ratio test, telescoping sums |
| `lab3_ai_sequences.py` | Discounted return and effective horizon, learning-rate schedules, Robbins-Monro sums, gradient descent on a quadratic, exponential moving average with bias correction, sinusoidal positional-encoding frequencies, tree sizes |
| `lab4_sequences_in_data.py` | Differences and cumulative sums, moving averages from partial sums, growth-rate fitting, doubling time, compound interest, loan amortization |
| `ch10_notebook.ipynb` | All four labs as a notebook |
| `exercises.py` | Coding exercises L1-L6 (fill in) |
| `solutions.py` | Worked solutions |

## Run

```bash
pip install numpy pytest
python lab1_sequences.py
python lab2_series_convergence.py
python lab3_ai_sequences.py
python lab4_sequences_in_data.py
pytest ../tests/test_ch10.py -q      # from this folder; or `pytest tests/test_ch10.py` from the repo root
```

## Key formulas checked in the code

- Arithmetic: `a_n = a_1 + (n-1)d`, `S_n = n/2 (2 a_1 + (n-1)d)`
- Geometric: `a_n = a_1 r^(n-1)`, `S_n = a_1 (1 - r^n)/(1 - r)` (`n a_1` if `r = 1`), infinite sum `a_1/(1 - r)` for `|r| < 1`
- Discounted return `r/(1 - gamma)`; gradient descent on `lam w^2/2` converges iff `0 < eta < 2/lam`
- EMA weights sum to `1 - beta^t` (bias correction)
- Loan payment `P = L i / (1 - (1+i)^-n)`
