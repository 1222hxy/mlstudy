"""
多变量线性回归: 向量化梯度下降 (Multiple Variable Linear Regression) 核心练习
对应课程: Andrew Ng Machine Learning Specialization - C1_W2_Lab02

本文件已剥离画图代码, 并修正了原 Notebook 里前后不一致/写反的地方:
1. 统一 compute_gradient 的返回值顺序为 (dj_dw, dj_db) (先 w 后 b, 与 docstring 及上周单变量版一致)
2. 统一 gradient_descent 的参数顺序与上周 gradient_descent.py 一致:
   (X, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function)
3. 保留多特征核心 4 个函数供练习, 内置分步自检 (含防原地修改 deepcopy 检查)

练习方式:
- 按顺序完成下面标有 TODO 的 4 个函数 (完成前可先保留 raise NotImplementedError).
- 每写完一个函数, 直接运行本文件:
    python regression/multiple_variable_gradient_descent.py
- 自检全部通过后, 会自动运行多特征训练实验并输出预测对比结果.
"""

import copy
import math
import numpy as np


# 训练数据: 3 套房子 (m=3 行), 每套 4 个特征 (n=4 列)
# 列含义: [Size(sqft), Bedrooms, Floors, Age]
X_train = np.array([
    [2104, 5, 1, 45],
    [1416, 3, 2, 40],
    [852,  2, 1, 35],
])
# 目标值: 3 套房子的真实价格 (千美元), shape=(3,)
y_train = np.array([460, 232, 178])

# 课程提供的一组接近最优解的参数, 专门用于验证 predict / compute_cost / compute_gradient
w_opt = np.array([0.39133535, 18.75376741, -53.36032453, -26.42131618])
b_opt = 785.1811367994083


# ============================================================================
# 练习 1: 多特征单样本预测 predict (向量化版)
# ============================================================================
def predict(x, w, b):
    """
    使用线性回归模型对单个多特征样本做预测 (Single prediction, vectorized).

    数学公式:
        f_{w,b}(x) = w · x + b = w_0*x_0 + w_1*x_1 + ... + w_{n-1}*x_{n-1} + b

    Args:
        x (ndarray (n,)): 单个样本的特征向量 (1-D, 共 n 个特征)
        w (ndarray (n,)): 权重向量 (1-D, 共 n 个权重)
        b (float):        偏置标量 (bias)

    Returns:
        p (float): 预测结果 (scalar)
    """
    # TODO: 用 np.dot 一行实现向量化预测, 然后删掉下面的 raise 语句
    # 提示: p = np.dot(x, w) + b
    p = np.dot(x,w) + b
    return p


# ============================================================================
# 练习 2: 多特征代价函数 compute_cost
# ============================================================================
def compute_cost(X, y, w, b):
    """
    计算多变量线性回归的均方误差代价 J(w, b).

    数学公式:
        f_{w,b}(X[i]) = np.dot(X[i], w) + b
        J(w, b) = (1 / (2 * m)) * sum_{i=0}^{m-1} (f_{w,b}(X[i]) - y[i]) ** 2

    Args:
        X (ndarray (m, n)): 训练特征矩阵, m 个样本, 每个样本 n 个特征
        y (ndarray (m,)):   目标值向量
        w (ndarray (n,)):   权重向量
        b (float):          偏置标量

    Returns:
        cost (float): 当前参数 (w, b) 对应的总代价 (scalar)
    """
    # TODO: 实现多特征 compute_cost, 然后删掉下面的 raise 语句
    # 提示:
    # 1. m = X.shape[0], 初始化 cost = 0.0
    # 2. 遍历 i in range(m):
    #      f_wb_i = np.dot(X[i], w) + b   (也可以直接调用上面写的 predict(X[i], w, b))
    #      cost += (f_wb_i - y[i]) ** 2
    # 3. cost = cost / (2 * m), 返回 cost
    
    m = X.shape[0]
    cost = 0.0

    for i in range(m):
        f_wb_i = predict(X[i],w,b)
        cost += (f_wb_i - y[i]) ** 2

    cost = (1 / (2 * m)) * cost
    return cost


# ============================================================================
# 练习 3: 多特征梯度计算 compute_gradient
# ============================================================================
def compute_gradient(X, y, w, b):
    """
    计算代价函数 J(w, b) 对权重向量 w 和偏置 b 的偏导数 (梯度).

    数学公式:
        err_i = (np.dot(X[i], w) + b) - y[i]
        dj_dw[j] = (1 / m) * sum_{i=0}^{m-1} err_i * X[i, j]   (for j = 0..n-1)
        dj_db    = (1 / m) * sum_{i=0}^{m-1} err_i

    注意 (已修正原 Notebook 写反的问题):
        这里统一返回 (dj_dw, dj_db), 先 w 后 b, 与 docstring 及单变量版保持一致!

    Args:
        X (ndarray (m, n)): 训练特征矩阵, m 个样本, n 个特征
        y (ndarray (m,)):   目标值向量
        w (ndarray (n,)):   权重向量
        b (float):          偏置标量

    Returns:
        dj_dw (ndarray (n,)): J 对权重向量 w 各分量的偏导数, shape=(n,)
        dj_db (float):        J 对偏置 b 的偏导数 (scalar)
    """
    # TODO: 实现多特征 compute_gradient, 然后删掉下面的 raise 语句
    # 提示:
    # 1. m, n = X.shape
    # 2. 初始化 dj_dw = np.zeros((n,)) 和 dj_db = 0.0
    # 3. 外层循环 for i in range(m):
    #      err = (np.dot(X[i], w) + b) - y[i]
    #      方式 A (双层循环): for j in range(n): dj_dw[j] += err * X[i, j]
    #      方式 B (向量化):   dj_dw += err * X[i]   (两种方式结果完全一致, 推荐都试试)
    #      dj_db += err
    # 4. 循环结束后 dj_dw = dj_dw / m, dj_db = dj_db / m
    # 5. return dj_dw, dj_db   (注意顺序: 先 dj_dw, 后 dj_db!)
    m, n = X.shape

    dj_dw = np.zeros((n,))
    dj_db = 0.0

    for i in range(m):
        err = predict(X[i],w,b) - y[i]
        dj_dw += err * X[i]
        dj_db += err

    dj_dw = dj_dw / m
    dj_db = dj_db / m
    return dj_dw, dj_db


# ============================================================================
# 练习 4: 多特征梯度下降主循环 gradient_descent
# ============================================================================
def gradient_descent(X, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function):
    """
    执行批量梯度下降 (Batch Gradient Descent), 通过 num_iters 轮迭代学习 w 和 b.

    核心更新公式 (向量化同时更新):
        dj_dw, dj_db = gradient_function(X, y, w, b)
        w = w - alpha * dj_dw    # 整条权重向量一次性同时更新
        b = b - alpha * dj_db

    Args:
        X (ndarray (m, n)): 训练特征矩阵
        y (ndarray (m,)):   目标值向量
        w_in (ndarray (n,)): 初始权重向量
        b_in (float):       初始偏置
        alpha (float):      学习率 (learning rate)
        num_iters (int):    迭代次数
        cost_function:      计算代价的函数
        gradient_function:  计算梯度的函数 (返回 dj_dw, dj_db)

    Returns:
        w (ndarray (n,)): 最终学到的权重向量
        b (float):        最终学到的偏置
        J_history (list): 每一轮迭代后的代价记录
    """
    # TODO: 实现多特征 gradient_descent, 然后删掉下面的 raise 语句
    # 提示:
    # 1. J_history = []
    # 2. w = copy.deepcopy(w_in)   # 深拷贝, 防止修改调用者传入的原始数组 w_in
    #    b = b_in
    # 3. for i in range(num_iters):
    #      (a) dj_dw, dj_db = gradient_function(X, y, w, b)
    #      (b) w = w - alpha * dj_dw
    #          b = b - alpha * dj_db
    #      (c) if i < 100000: J_history.append(cost_function(X, y, w, b))
    #      (d) if i % math.ceil(num_iters / 10) == 0:
    #              print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")
    # 4. return w, b, J_history
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        if i < 100000:
            J_history.append(cost_function(X, y, w, b))
        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

    
    return w, b, J_history





# ============================================================================
# 下方为自检测试与实验代码 (无需修改, 写完上面的函数后直接运行即可)
# ============================================================================
def _check_exercise_1():
    p_simple = predict(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 5.0)
    assert math.isclose(p_simple, 16.0, rel_tol=1e-9), f"简单用例期望 16.0, 实际得到 {p_simple}"

    p_house0 = predict(X_train[0], w_opt, b_opt)
    assert math.isclose(p_house0, 460.0, abs_tol=1e-4), f"第 0 套房预测期望约 460.0, 实际得到 {p_house0}"
    print("[通过] 练习 1: predict")


def _check_exercise_2():
    cost_zero_params = compute_cost(X_train, y_train, np.zeros(4), 0.0)
    assert math.isclose(cost_zero_params, 49518.0, rel_tol=1e-9), (
        f"w=0, b=0 时期望 49518.0, 实际得到 {cost_zero_params}"
    )

    cost_opt = compute_cost(X_train, y_train, w_opt, b_opt)
    assert cost_opt < 1e-10, f"最优参数附近代价应接近 0, 实际得到 {cost_opt}"
    print("[通过] 练习 2: compute_cost")


def _check_exercise_3():
    dj_dw, dj_db = compute_gradient(X_train, y_train, np.zeros(4), 0.0)
    # 检查返回值顺序是否已统一为 (dj_dw, dj_db)
    assert isinstance(dj_dw, np.ndarray) and dj_dw.shape == (4,), (
        f"第 1 个返回值 dj_dw 应是 shape=(4,) 的数组, 实际得到 {type(dj_dw)} {getattr(dj_dw, 'shape', '')} "
        f"(请检查是否和 dj_db 写反了)"
    )
    assert np.ndim(dj_db) == 0, f"第 2 个返回值 dj_db 应是标量, 实际维度为 {np.ndim(dj_db)}"

    expected_dw_zero = np.array([-1448008 / 3, -3352 / 3, -1102 / 3, -12070.0])
    assert np.allclose(dj_dw, expected_dw_zero, rtol=1e-6), f"w=0,b=0 时 dj_dw 期望 {expected_dw_zero}, 实际 {dj_dw}"
    assert math.isclose(dj_db, -290.0, rel_tol=1e-9), f"w=0,b=0 时 dj_db 期望 -290.0, 实际 {dj_db}"

    dj_dw_opt, dj_db_opt = compute_gradient(X_train, y_train, w_opt, b_opt)
    expected_dw_opt = np.array([-2.72623577e-03, -6.27197263e-06, -2.21745578e-06, -6.92403391e-05])
    assert np.allclose(dj_dw_opt, expected_dw_opt, rtol=1e-3), f"最优处 dj_dw 不匹配: {dj_dw_opt}"
    assert math.isclose(dj_db_opt, -1.6739251122999121e-06, rel_tol=1e-3), f"最优处 dj_db 不匹配: {dj_db_opt}"
    print("[通过] 练习 3: compute_gradient (顺序已统一为 dj_dw, dj_db)")


def _check_exercise_4():
    w_in = np.zeros(4)
    w_in_backup = w_in.copy()
    alpha = 5.0e-7

    w1, b1, J1 = gradient_descent(
        X_train, y_train, w_in, 0.0, alpha, 1, compute_cost, compute_gradient
    )
    # 验证没有原地篡改调用者传入的 w_in
    assert np.array_equal(w_in, w_in_backup), "gradient_descent 修改了外部传入的 w_in, 请使用 copy.deepcopy(w_in)"

    expected_dw_zero = np.array([-1448008 / 3, -3352 / 3, -1102 / 3, -12070.0])
    assert np.allclose(w1, -alpha * expected_dw_zero, rtol=1e-6), f"第 1 步后 w1 不正确: {w1}"
    assert math.isclose(b1, -alpha * (-290.0), rel_tol=1e-9), f"第 1 步后 b1 不正确: {b1}"
    assert len(J1) == 1, f"迭代 1 步后 J_history 长度应为 1, 实际为 {len(J1)}"
    print("[通过] 练习 4: gradient_descent 单步更新与深拷贝检查")


def run_experiments():
    np.set_printoptions(precision=2)  # 控制 NumPy 数组打印保留 2 位小数

    print("\n" + "=" * 65)
    print("实验: 多变量梯度下降 (alpha = 5.0e-7, iterations = 1000)")
    print("=" * 65)
    initial_w = np.zeros_like(w_opt)
    initial_b = 0.0
    iterations = 1000
    alpha = 5.0e-7

    w_final, b_final, J_hist = gradient_descent(
        X_train, y_train,
        w_in=initial_w, b_in=initial_b,
        alpha=alpha, num_iters=iterations,
        cost_function=compute_cost,
        gradient_function=compute_gradient,
    )

    print(f"\n最终学到的参数: w = {w_final}, b = {b_final:0.2f}")
    print(f"最终代价 Cost : {J_hist[-1]:.2f}")

    print("\n--- 训练集预测值 vs 真实值 ---")
    m, _ = X_train.shape
    for i in range(m):
        pred = predict(X_train[i], w_final, b_final)
        print(f"样本 {i}: prediction = {pred:6.2f}, target = {y_train[i]}")

    print("\n思考提示:")
    print("  可以看到预测值 (426 / 286 / 171) 离真实值 (460 / 232 / 178) 还有差距.")
    print("  原因: 面积(2104) 和楼层(1) 量级差了上千倍, 迫使 alpha 只能取极小值 5e-7.")
    print("  下一节 Lab 的 Feature Scaling (特征缩放) 会彻底解决这个问题!")


if __name__ == "__main__":
    checks = [_check_exercise_1, _check_exercise_2, _check_exercise_3, _check_exercise_4]
    all_passed = True
    for check in checks:
        try:
            check()
        except NotImplementedError as err:
            print(f"[待完成] {err}")
            all_passed = False
            break
        except AssertionError as err:
            print(f"[未通过] {check.__name__}: {err}")
            all_passed = False
            break

    if all_passed:
        run_experiments()
