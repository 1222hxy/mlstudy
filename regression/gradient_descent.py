"""
单变量线性回归：梯度下降(Gradient Descent)核心代码练习
对应课程：Andrew Ng Machine Learning Specialization - C1_W1_Lab04

本文件已剥离所有复杂绘图代码，只保留最核心的 3 个函数：
1. compute_cost      计算代价函数 J(w, b)
2. compute_gradient  计算偏导数(梯度)dj_dw, dj_db
3. gradient_descent  迭代更新参数 w, b

练习方式：
- 按顺序完成下面标有 TODO 的 3 个函数(完成前可先保留 raise NotImplementedError).
- 每写完一个函数，直接运行本文件：python regression/gradient_descent.py
- 底部的自检函数会自动验证你写的每个函数是否正确，全部通过后会运行收敛与发散实验.
"""

import math
import numpy as np


# 训练数据：房屋面积(千平方英尺) -> 房价(千美元)
# 真实规律很明显：y = 200 * x + 100，方便验证梯度下降最后是否学对
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])


# ============================================================================
# 练习 1：计算代价函数 compute_cost
# ============================================================================
def compute_cost(x, y, w, b):
    """
    计算线性回归的均方误差代价 J(w, b).

    数学公式：
        f_wb(x[i]) = w * x[i] + b
        J(w, b) = (1 / (2 * m)) * sum_{i=0}^{m-1} (f_wb(x[i]) - y[i]) ** 2

    说明：
        和之前 cost_func.py 传入 y_hat 不同，这里直接传入 w, b，
        方便梯度下降每一轮迭代直接调用 cost_function(x, y, w, b).

    Args:
        x (ndarray (m,)): 特征数据，共 m 个样本
        y (ndarray (m,)): 目标值，共 m 个样本
        w, b (float):     模型参数

    Returns:
        total_cost (float): 当前参数 (w, b) 对应的代价
    """
    # TODO: 按公式实现 compute_cost，然后删掉下面的 raise 语句
    # 提示：
    # 1. m = x.shape[0]
    # 2. 用 for 循环累加每个样本的平方误差 (f_wb - y[i]) ** 2
    # 3. 最后乘以 1 / (2 * m) 并返回
    m = x.shape[0]
    cost_sum = 0
    for i in range(m):
        f_wb = w * x[i] + b
        cost = (f_wb - y[i]) ** 2
        cost_sum += cost

    return (1 / (2 * m)) * cost_sum


# ============================================================================
# 练习 2：计算梯度 compute_gradient
# ============================================================================
def compute_gradient(x, y, w, b):
    """
    计算代价函数 J(w, b) 对参数 w 和 b 的偏导数(梯度).

    数学公式：
        f_wb(x[i]) = w * x[i] + b
        dj_dw = (1 / m) * sum_{i=0}^{m-1} (f_wb(x[i]) - y[i]) * x[i]
        dj_db = (1 / m) * sum_{i=0}^{m-1} (f_wb(x[i]) - y[i])

    Args:
        x (ndarray (m,)): 特征数据，共 m 个样本
        y (ndarray (m,)): 目标值，共 m 个样本
        w, b (float):     当前模型参数

    Returns:
        dj_dw (float): J 对 w 的偏导数
        dj_db (float): J 对 b 的偏导数
    """
    # TODO: 按公式实现 compute_gradient，然后删掉下面的 raise 语句
    # 提示：
    # 1. m = x.shape[0]，初始化 dj_dw = 0.0, dj_db = 0.0
    # 2. 遍历 i in range(m)：
    #      f_wb = w * x[i] + b
    #      error = f_wb - y[i]
    #      dj_dw += error * x[i]
    #      dj_db += error
    # 3. 循环结束后分别除以 m，返回 dj_dw, dj_db

    m = x.shape[0]
    dj_dw = 0
    dj_db = 0

    for i in range(m): 
        f_wb = w * x[i] + b
        error = f_wb - y[i]
        dj_db += error
        dj_dw += error * x[i]

    dj_db = 0.5 * dj_db
    dj_dw = 0.5 * dj_dw

    return dj_dw, dj_db

    


# ============================================================================
# 练习 3：实现梯度下降主循环 gradient_descent
# ============================================================================
def gradient_descent(x, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function):
    """
    执行梯度下降，通过 num_iters 轮迭代不断更新 w 和 b.

    核心更新公式(注意要“同时更新”)：
        dj_dw, dj_db = gradient_function(x, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

    Args:
        x (ndarray (m,)):  特征数据
        y (ndarray (m,)):  目标值
        w_in, b_in (float): 参数初始值
        alpha (float):     学习率 (learning rate)
        num_iters (int):   迭代次数
        cost_function:     计算代价的函数
        gradient_function: 计算梯度的函数

    Returns:
        w (float):         迭代结束后的最终 w
        b (float):         迭代结束后的最终 b
        J_history (list):  每一轮迭代后的代价记录
        p_history (list):  每一轮迭代后的参数记录 [[w, b], ...]
    """
    # TODO: 实现梯度下降主循环，然后删掉下面的 raise 语句
    # 提示：
    # 1. 初始化 J_history = [], p_history = [], w = w_in, b = b_in
    # 2. 循环 for i in range(num_iters):
    #      (a) 调用 gradient_function(x, y, w, b) 计算 dj_dw, dj_db
    #      (b) 更新参数：w = w - alpha * dj_dw；b = b - alpha * dj_db
    #      (c) 记录历史(可加 if i < 100000 防止内存占用过大)：
    #          J_history.append(cost_function(x, y, w, b))
    #          p_history.append([w, b])
    #      (d) 每隔 math.ceil(num_iters / 10) 轮打印一次进度：
    #          Iteration, Cost, dj_dw, dj_db, w, b
    # 3. 返回 w, b, J_history, p_history

    J_history = []
    p_history = []
    b = b_in
    w = w_in

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b)
        # 注意同步更新
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        if i < 100000:
            J_history.append(cost_function(x, y, w, b))
            p_history.append([w, b])

        if i % math.ceil(num_iters / 10) == 0:
            print(
                f"Iteration {i}: Cost {J_history[-1]:.2f}, "
                f"dj_dw {dj_dw:.3f}, dj_db {dj_db:.3f}, "
                f"w {w:.3f}, b {b:.3f}"
            )

    return w, b, J_history, p_history




# ============================================================================
# 下方为自检测试与实验代码(无需修改，写完上面的函数后直接运行即可)
# ============================================================================
def _check_exercise_1():
    cost_zero = compute_cost(x_train, y_train, 200.0, 100.0)
    assert math.isclose(cost_zero, 0.0, abs_tol=1e-9), f"期望 0.0，实际得到 {cost_zero}"

    cost_origin = compute_cost(x_train, y_train, 0.0, 0.0)
    assert math.isclose(cost_origin, 85000.0, rel_tol=1e-9), f"期望 85000.0，实际得到 {cost_origin}"
    print("[通过] 练习 1: compute_cost")


def _check_exercise_2():
    dj_dw, dj_db = compute_gradient(x_train, y_train, 0.0, 0.0)
    assert math.isclose(dj_dw, -650.0, rel_tol=1e-9), f"w=0,b=0 时 dj_dw 期望 -650.0，实际得到 {dj_dw}"
    assert math.isclose(dj_db, -400.0, rel_tol=1e-9), f"w=0,b=0 时 dj_db 期望 -400.0，实际得到 {dj_db}"

    dj_dw2, dj_db2 = compute_gradient(x_train, y_train, 100.0, 50.0)
    assert math.isclose(dj_dw2, -325.0, rel_tol=1e-9), f"w=100,b=50 时 dj_dw 期望 -325.0，实际得到 {dj_dw2}"
    assert math.isclose(dj_db2, -200.0, rel_tol=1e-9), f"w=100,b=50 时 dj_db 期望 -200.0，实际得到 {dj_db2}"

    dj_dw3, dj_db3 = compute_gradient(x_train, y_train, 200.0, 100.0)
    assert math.isclose(dj_dw3, 0.0, abs_tol=1e-9), f"最优点 dj_dw 期望 0.0，实际得到 {dj_dw3}"
    assert math.isclose(dj_db3, 0.0, abs_tol=1e-9), f"最优点 dj_db 期望 0.0，实际得到 {dj_db3}"
    print("[通过] 练习 2: compute_gradient")


def _check_exercise_3():
    # 先测 1 步迭代，验证是否严格按“同时更新”计算
    w1, b1, J1, p1 = gradient_descent(
        x_train, y_train, 0.0, 0.0, 1e-2, 1, compute_cost, compute_gradient
    )
    assert math.isclose(w1, 6.5, rel_tol=1e-9), f"第 1 步后 w 期望 6.5，实际得到 {w1}"
    assert math.isclose(b1, 4.0, rel_tol=1e-9), f"第 1 步后 b 期望 4.0，实际得到 {b1}"
    assert len(J1) == 1 and len(p1) == 1, "J_history 和 p_history 长度应等于迭代次数"
    print("[通过] 练习 3: gradient_descent 单步更新检查")


def run_experiments():
    print("\n" + "=" * 60)
    print("实验 1：正常学习率(alpha = 1e-2, iterations = 10000)—— 观察收敛")
    print("=" * 60)
    w_final, b_final, J_hist, _ = gradient_descent(
        x_train, y_train,
        w_in=0.0, b_in=0.0,
        alpha=1e-2, num_iters=10000,
        cost_function=compute_cost,
        gradient_function=compute_gradient,
    )
    print(f"\n最终学到的参数: w = {w_final:.4f}, b = {b_final:.4f}")
    print(f"最终代价 Cost : {J_hist[-1]:.6e}")
    assert abs(w_final - 200.0) < 0.1 and abs(b_final - 100.0) < 0.1, "参数未能收敛到 (200, 100) 附近"

    print("\n--- 使用学到的模型做预测 ---")
    for size in (1.0, 1.2, 2.0):
        pred = w_final * size + b_final
        print(f"{int(size * 1000)} sqft 房屋预测价格: {pred:.1f} 千美元")

    print("\n" + "=" * 60)
    print("实验 2：学习率过大(alpha = 0.8, iterations = 10)—— 观察发散")
    print("=" * 60)
    w_div, b_div, J_div, _ = gradient_descent(
        x_train, y_train,
        w_in=0.0, b_in=0.0,
        alpha=8.0e-1, num_iters=10,
        cost_function=compute_cost,
        gradient_function=compute_gradient,
    )
    print(f"\n发散后参数: w = {w_div:.2e}, b = {b_div:.2e}, Cost = {J_div[-1]:.2e}")
    print("观察要点：Cost 越来越大，且 w/b 与梯度正负反复震荡 -> 说明 alpha 太大了！")


if __name__ == "__main__":
    checks = [_check_exercise_1, _check_exercise_2, _check_exercise_3]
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
