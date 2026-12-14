# Machine learning notes

I'm studying artificial intelligence at BNBU. This is my notebook for Andrew Ng’s Machine Learning Specialization, with Python exercises and notes in English and Chinese.

## A small regression experiment

[This NumPy script](regression/week2/gradient.py) uses two features to predict three target values. From the repository root, run it with Python 3 and NumPy.

```bash
python -m pip install numpy
python regression/week2/gradient.py
```

Starting with zero weights and bias, the script takes 1,000 gradient steps at a learning rate of 0.01.

| Input | Target | Prediction after 1,000 steps |
| --- | ---: | ---: |
| (1, 2) | 5 | 4.9621 |
| (3, 4) | 10 | 9.9899 |
| (5, 6) | 15 | 15.0177 |

The script records the cost **after** each update. The value printed as `Initial Cost` is the cost after step 1 (27.7393). By step 1,000 it is 0.000309. These are training results on just three examples.

### Why can different weights fit the same data?

In every row, the second feature is the first feature plus one. With a bias term, that makes one column of the design matrix redundant. Both of these models fit all three rows exactly.

```python
y_a = 2.5 * X[:, 0] + 2.5
y_b = 2.5 * X[:, 1]
```

Try the input (1, 4). The first model predicts 5 and the second predicts 10. This is where linear algebra shows up in the code. A low training cost alone can't tell us which prediction to trust.

## Study guide

| Topic | Files |
| --- | --- |
| Predictions and squared error | [Model](regression/model_representation.py) · [Cost function](regression/cost_func.py) |
| Gradient descent | [One feature](regression/gradient_descent.py) · [Multiple features](regression/multiple_variable_gradient_descent.py) |
| Vectorization | [NumPy exercises](regression/numpy_vectorization.py) · [Shape and dot product notes](regression/week2/notes.py) |
| Visualizing the cost surface | [Interactive plot](regression/cost_visualization.py) · Requires Matplotlib and a desktop with Tk support |

The repository includes course materials, adapted exercises and personal practice scripts.
