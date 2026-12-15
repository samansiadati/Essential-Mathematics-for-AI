# Chapter 8: Coordinate Systems and Graphs

Code for the **Code Lab** of Chapter 8 of *Essential Mathematics for AI*.

| File | Book section | What it covers |
|---|---|---|
| `lab1_points_distances.py` | Lab 1 | Manhattan/Euclidean/Chebyshev distances, midpoint, interpolation, unit-ball figure |
| `lab2_lines_circles.py` | Lab 2 | line from two points, parallel/perpendicular, point-to-line distance, intersections, circles, shoelace area |
| `lab3_polar_images_boxes.py` | Lab 3 | polar coordinates with `atan2`, image coordinates (y axis flipped), bounding boxes and IoU |
| `lab4_geometry_in_ai.py` | Lab 4 | feature scaling and nearest neighbors, k-NN, distance to a decision boundary, mixup, distances in high dimensions |
| `ch08_notebook.ipynb` | Labs 1-4 | all four labs in one notebook, figure inline (works in Colab) |
| `exercises.py` | Lab exercises L1-L6 | starter code: fill in the functions |
| `solutions.py` | Lab exercises L1-L6 | worked solutions (try the exercises first!) |

Uses **NumPy** and **Matplotlib** (both already in the repository's `requirements.txt`).

## Run

```bash
# from the repository root
python ch08_coordinate_systems/lab1_points_distances.py     # also writes figures/unit_balls.png
python ch08_coordinate_systems/lab2_lines_circles.py
python ch08_coordinate_systems/lab3_polar_images_boxes.py
python ch08_coordinate_systems/lab4_geometry_in_ai.py
```

Or open `ch08_notebook.ipynb` in Jupyter or Google Colab. The generated `figures/` folder can be added to `.gitignore`.
