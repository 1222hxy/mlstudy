import numpy as np
import matplotlib.pyplot as plt


def compute_regression_prediction(x,w,b):
    """
    Computes the regression for linear regression.

    Args:
          x (ndarray (m,)): Data, m examples 
          w,b (scalar)    : model parameters  
        
    Returns
        y_hat (ndarray (m,)) 
    """

    m = x.shape[0]
    y_hat = np.zeros(m)

    for i in range(m):
        f_wb = w * x[i] + b
        y_hat[i] = f_wb

    return y_hat


def compute_cost(x, y, y_hat):
    """
    Computes the cost function for linear regression.

    Args:
      x (ndarray (m,)): Data, m examples
      y (ndarray (m,)): target values
      w,b (scalar)    : model parameters

    Returns
        total_cost (float): The cost of using w,b as the parameters for linear regression
               to fit the data points in x and y
    """
    # number of training examples
    m = x.shape[0]
    cost_sum = 0

    for i in range(m):
        cost = (y[i] - y_hat[i]) ** 2
        cost_sum += cost

    total_cost = (1 / (2 * m)) * cost_sum

    return total_cost


x_train = np.array([1.0, 2.0])  # (size in 1000 square feet)
y_train = np.array([300.0, 500.0])  # (price in 1000s of dollars)

if __name__ == "__main__":
    from cost_visualization import main
    main(x_train, y_train)
