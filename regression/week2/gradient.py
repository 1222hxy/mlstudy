import numpy as np


X = np.array([[1, 2],
              [3, 4],
              [5, 6]])

y = np.array([5, 10, 15])
w = np.array([1, 2])
b = 0

def compute_gradient(X, y, w, b):
    m = X.shape[0]

    error = X @ w + b -y

    dj_dw = X.T @ error / m
    dj_db = np.mean(error)

    return dj_dw,dj_db


def compute_cost(X, y, w, b):
    m = X.shape[0]

    error = X @ w + b - y
    cost = np.sum(error ** 2) / (2 * m)

    return cost

def gradient_descent(X, y, w_in, b_in,
                     cost_function, gradient_function,
                     alpha, num_iters):

    # 1. Initialize parameters
    w = w_in.copy()
    b = b_in

    # 2. Create J_history
    J_history = []
    # 3. Start iterations
    for i in range(num_iters):
        # 4. Compute gradients
        dj_dw, dj_db = gradient_function(X, y, w, b)

        # 5. Update w and b
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        # 6. Record cost
        J_history.append(cost_function(X, y, w, b))

    # 7. Return results
    return w, b, J_history



w_init = np.zeros(X.shape[1])
b_init = 0

w_final, b_final, J_history = gradient_descent(
    X, y,
    w_init, b_init,
    compute_cost,
    compute_gradient,
    alpha=0.01,
    num_iters=1000
)

print("Final w:", w_final)
print("Final b:", b_final)
print("Initial Cost:", J_history[0])
print("Final Cost:", J_history[-1])