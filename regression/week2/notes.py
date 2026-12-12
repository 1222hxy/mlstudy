import numpy as np

x = np.array([1, 2, 3])
w = np.array([4, 5, 6])

X = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

# Common NumPy operations

# 点积: 对应元素相乘后求和。这里两个向量都是一维的，所以两种写法结果相同。
print("Dot product:", np.dot(x, w))
print("x @ w:", x @ w)  # For two 1D arrays, @ also computes the dot product.
print("Sum:", np.sum(x))
print("Mean:", np.mean(x))
print("Standard deviation:", np.std(x))

# 转置: 交换行和列，X 的形状从 (3, 2) 变成 (2, 3)。
print("Transpose:\n", X.T)
print("Array shape:", X.shape)

"""
Computing the cost with NumPy

# 代价函数: 将所有样本的预测误差平方后求和，再除以 2m，m 是样本数。
cost = np.sum(error ** 2) / (2 * m)
"""

"""
Computing the gradient with NumPy

# 这里 X 有两个特征，公式中的 w 需要两个权重，可参考 gradient.py。
# Error = predicted value - observed value
# 误差: 预测值减去真实值，正数表示预测偏高。
error = X @ w + b - y

# 权重梯度: 每个特征分别与误差向量做点积，再除以样本数。
dj_dw = X.T @ error / m
# 偏置梯度: 所有样本误差的平均值。
dj_db = np.mean(error)


"""



"""
Gradient descent with NumPy

J_history = []  # Store the cost after each iteration.

# Copy the weights to avoid modifying the original array.
w = w_in.copy()
b = b_in

# Update the parameters at each iteration.
for i in range(num_iters):
    dj_dw, dj_db = gradient_function(X, y, w, b)

    # 参数更新: 沿梯度的反方向调整权重和偏置，学习率 alpha 控制步长。
    w = w - alpha * dj_dw
    b = b - alpha * dj_db
    J_history.append(cost_function(X, y, w, b))  # Compute and record the cost.

return w, b, J_history
"""
