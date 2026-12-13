# Chapter 6: Functions and Graphs

Code for the **Code Lab** of Chapter 6 of *Essential Mathematics for AI*.

| File | Book section | What it covers |
|---|---|---|
| `lab1_functions.py` | Lab 1 | vertical line test, domains in code, composition order, inverse functions, even/odd symmetry |
| `lab2_plotting.py` | Lab 2 | Matplotlib figures: function gallery, transformations, an inverse pair, activation functions |
| `lab3_transformations_rates.py` | Lab 3 | `a*f(b*(x-h))+k`, average and local rates of change, sigmoid steepness, softmax temperature |
| `lab4_activations_losses.py` | Lab 4 | activations, cross-entropy, Gaussian density, depth needs nonlinearity, XOR network, positional encoding |
| `ch06_notebook.ipynb` | Labs 1-4 | all four labs in one notebook, figures inline (works in Colab) |
| `exercises.py` | Lab exercises L1-L6 | starter code: fill in the functions |
| `solutions.py` | Lab exercises L1-L6 | worked solutions (try the exercises first!) |

This chapter uses **Matplotlib** (already listed in the repository's `requirements.txt`).

## Run

```bash
# from the repository root
python ch06_functions_graphs/lab1_functions.py
python ch06_functions_graphs/lab2_plotting.py          # writes PNG files into ch06_functions_graphs/figures/
python ch06_functions_graphs/lab3_transformations_rates.py
python ch06_functions_graphs/lab4_activations_losses.py
```

Or open `ch06_notebook.ipynb` in Jupyter or Google Colab. The generated `figures/` folder can be added to `.gitignore`.
