"""
C1_W2_Lab01: Python, NumPy and Vectorization (Python, NumPy 与向量化)
中英文混合逐行教学版 (Bilingual Line-by-Line Study Script)

使用方式 (How to use):
    直接运行查看每一节的输出:
        python regression/numpy_vectorization.py
    也可以在最底部的 __main__ 里按需注释掉其他章节, 只跑你想看的那一节.

目录 (Outline):
    3.3  Vector Creation              创建一维向量 (1-D array)
    3.4.1 Vector Indexing             向量索引 (取单个元素)
    3.4.2 Vector Slicing              向量切片 (start:stop:step)
    3.4.3 Single Vector Operations    单向量运算 (取反 / 求和 / 均值 / 平方)
    3.4.4 Vector-Vector Element-wise  向量逐元素运算
    3.4.5 Scalar-Vector Operations    标量与向量运算
    3.4.6 Vector Dot Product          向量点积 (for 循环 vs np.dot)
    3.4.7 Need for Speed              速度对比 (Vectorization vs Loop)
    3.4.8 Course 1 Common Pattern     课程常见写法: X[i] 与 w 做点积
    4.3  Matrix Creation              创建二维矩阵 (2-D array)
    4.4.1 Matrix Indexing & Reshape   矩阵索引与 reshape
    4.4.2 Matrix Slicing              矩阵二维切片 (行切片, 列切片)
"""

import time  # 导入 time 模块, 用于计时 (measure execution time)
import numpy as np  # 导入 NumPy 并按惯例简写为 np (unofficial standard alias)


def print_header(title):
    """打印章节分隔标题 (Print a section banner)."""
    print("\n" + "=" * 70)  # 打印空行和 70 个等号作为分隔线
    print(title)  # 打印本节标题
    print("=" * 70)  # 再打印一行分隔线


# ============================================================================
# 3.3 Vector Creation (创建 1-D 向量)
# 核心概念:
#   - 1-D array (一维数组) 在本课程中用来表示 Vector (向量)
#   - shape (形状): 一维数组的 shape 是 (n,), 只有一个数字, 表示有 n 个元素
#   - dtype (数据类型): 数组里所有元素类型相同, 如 float64 或 int64
# ============================================================================
def section_3_3_vector_creation():
    print_header("3.3 Vector Creation (创建一维向量)")

    # --- A. 传入 shape (形状) 来创建数组 ---
    # np.zeros(4): 创建长度为 4 的全 0 一维数组, 默认 dtype 为 float64
    a = np.zeros(4)
    # f-string 格式化打印数组内容, shape (形状) 和 dtype (元素数据类型)
    print(f"np.zeros(4)             : a = {a}, shape = {a.shape}, dtype = {a.dtype}")

    # np.zeros((4,)): 显式传入单元素元组 (4,) 作为 shape, 效果与 np.zeros(4) 完全一致
    # 注意: Python 里单个元素的 tuple 必须加逗号 (4,), 否则 (4) 只是普通整数 4
    a = np.zeros((4,))
    print(f"np.zeros((4,))          : a = {a}, shape = {a.shape}, dtype = {a.dtype}")

    # np.random.random_sample(4): 创建长度为 4 的数组, 元素是 [0.0, 1.0) 之间的随机浮点数
    a = np.random.random_sample(4)
    print(f"random_sample(4)        : a = {a}, shape = {a.shape}, dtype = {a.dtype}")

    # --- B. 不以 shape tuple 为参数, 而是按特定规则创建的数组 ---
    # np.arange(4.): 生成从 0.0 到 3.0 的等差序列 (不含 4.), 因为写了小数点 4., 所以是 float64
    a = np.arange(4.0)
    print(f"np.arange(4.)           : a = {a}, shape = {a.shape}, dtype = {a.dtype}")

    # np.random.rand(4): 生成 4 个 [0, 1) 均匀分布随机数 (直接传维度大小, 不能传 tuple)
    a = np.random.rand(4)
    print(f"np.random.rand(4)       : a = {a}, shape = {a.shape}, dtype = {a.dtype}")

    # --- C. 手动指定元素值 (Manual specification) ---
    # np.array([5, 4, 3, 2]): 用 Python 列表创建整数数组, dtype 为整型 (int64 或 int32)
    a = np.array([5, 4, 3, 2])
    print(f"np.array([5,4,3,2])     : a = {a}, shape = {a.shape}, dtype = {a.dtype}")

    # 只要列表里有一个浮点数 (5.), NumPy 就会把整个数组统一转成 float64 (保证同类型)
    a = np.array([5.0, 4, 3, 2])
    print(f"np.array([5.,4,3,2])    : a = {a}, shape = {a.shape}, dtype = {a.dtype}")


# ============================================================================
# 3.4.1 Vector Indexing (向量索引)
# 核心概念:
#   - Indexing (索引): 用下标取数组中的单个元素, 下标从 0 开始 (0 to n-1)
#   - 负数索引 (negative index): 从末尾倒着数, -1 是最后一个, -2 是倒数第二个
# ============================================================================
def section_3_4_1_indexing():
    print_header("3.4.1 Vector Indexing (向量索引)")

    # 生成 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] 共 10 个整数的 1-D array
    a = np.arange(10)
    print("a =", a)  # 打印整个数组

    # a[2] 取出第 3 个元素 (下标从 0 开始: 0, 1, 2)
    # 单个元素是 scalar (标量, 0 维), 所以它的 .shape 是空元组 ()
    print(f"a[2].shape = {a[2].shape}, a[2] = {a[2]} (scalar / 标量, 0-D)")

    # a[-1] 取最后一个元素 (9); a[-2] 取倒数第二个元素 (8)
    print(f"a[-1] = {a[-1]} (最后一个元素 / last element)")
    print(f"a[-2] = {a[-2]} (倒数第二个元素 / second-to-last element)")

    # 越界访问演示 (Out-of-bounds error): a 只有下标 0~9, 访问 a[10] 会报 IndexError
    try:
        c = a[10]  # 故意访问不存在的第 11 个元素, 触发异常
    except Exception as e:  # 捕获异常对象并赋值给变量 e  # noqa: BLE001
        print("访问 a[10] 报错 (Error message):")
        print(" ", e)  # 打印具体报错信息


# ============================================================================
# 3.4.2 Vector Slicing (向量切片)
# 核心概念:
#   - Slicing (切片): 语法为 a[start:stop:step]
#   - 记忆口诀: "含头不含尾" (includes start, excludes stop), step 是步长
# ============================================================================
def section_3_4_2_slicing():
    print_header("3.4.2 Vector Slicing (向量切片 start:stop:step)")

    a = np.arange(10)  # 创建 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    print(f"a        = {a}")

    # 从索引 2 开始, 到索引 7 之前结束 (即 2,3,4,5,6), 步长 1
    c = a[2:7:1]
    print("a[2:7:1] =", c, "  # 索引 2~6, 步长 1")

    # 从索引 2 开始, 到索引 7 之前结束, 步长 2 (隔一个取一个: 2, 4, 6)
    c = a[2:7:2]
    print("a[2:7:2] =", c, "  # 索引 2~6, 步长 2")

    # 省略 stop: 从索引 3 开始一直取到末尾
    c = a[3:]
    print("a[3:]    =", c, "  # 索引 3 到末尾")

    # 省略 start: 从开头 (0) 取到索引 3 之前 (即 0, 1, 2)
    c = a[:3]
    print("a[:3]    =", c, "  # 开头到索引 2")

    # 省略 start 和 stop: 取出全部元素 (常用于拷贝或占位)
    c = a[:]
    print("a[:]     =", c, "  # 所有元素")


# ============================================================================
# 3.4.3 Single Vector Operations (单向量运算)
# 核心概念:
#   - NumPy 可以直接对整个向量做数学运算, 不需要写 for 循环
# ============================================================================
def section_3_4_3_single_vector_ops():
    print_header("3.4.3 Single Vector Operations (单向量运算)")

    a = np.array([1, 2, 3, 4])  # 创建一维向量 [1, 2, 3, 4]
    print(f"a             : {a}")

    b = -a  # 对每个元素取相反数 (negate every element): [-1, -2, -3, -4]
    print(f"b = -a        : {b}")

    b = np.sum(a)  # 对所有元素求和 (sum all elements), 返回一个标量 10
    print(f"b = np.sum(a) : {b}")

    b = np.mean(a)  # 求所有元素的平均值 (average/mean), 返回浮点数 2.5
    print(f"b = np.mean(a): {b}")

    b = a**2  # 对每个元素分别求平方 (square element-wise): [1, 4, 9, 16]
    print(f"b = a**2      : {b}")


# ============================================================================
# 3.4.4 Vector-Vector Element-wise Operations (向量与向量的逐元素运算)
# 核心概念:
#   - Element-wise (逐元素): 两个等长向量相加 c[i] = a[i] + b[i]
#   - 要求两个向量 shape 必须一致 (除非触发广播 Broadcasting), 否则报错
# ============================================================================
def section_3_4_4_vector_vector_ops():
    print_header("3.4.4 Vector-Vector Element-wise (向量逐元素运算)")

    a = np.array([1, 2, 3, 4])  # 长度为 4 的向量 a
    b = np.array([-1, -2, 3, 4])  # 长度为 4 的向量 b
    # 对应位置相加: [1+(-1), 2+(-2), 3+3, 4+4] = [0, 0, 6, 8]
    print(f"a + b (element-wise) = {a + b}")

    # 演示长度不匹配时的报错 (Mismatched shape error)
    c = np.array([1, 2])  # 长度为 2 的向量 c, 与长度为 4 的 a 维度不匹配
    try:
        d = a + c  # 尝试把 shape (4,) 和 shape (2,) 相加, 触发 ValueError
    except Exception as e:
        print("长度不匹配 a + c 报错 (Error message):")
        print(" ", e)


# ============================================================================
# 3.4.5 Scalar-Vector Operations (标量与向量运算)
# 核心概念:
#   - Scalar (标量) 乘以 Vector (向量): 标量会乘到向量的每一个元素上 (Scaling)
# ============================================================================
def section_3_4_5_scalar_vector_ops():
    print_header("3.4.5 Scalar-Vector Operations (标量与向量运算)")

    a = np.array([1, 2, 3, 4])  # 创建向量 [1, 2, 3, 4]
    b = 5 * a  # 标量 5 乘以 a 的每个元素 -> [5, 10, 15, 20]
    print(f"b = 5 * a : {b}")


# ============================================================================
# 3.4.6 Vector Dot Product (向量点积)
# 数学公式: x = sum_{i=0}^{n-1} a[i] * b[i]
# 核心概念:
#   - 先对应元素相乘 (element-wise multiply), 再全部求和 (sum)
#   - 两个向量长度必须相同, 结果是一个 scalar (标量)
# ============================================================================
def my_dot(a, b):
    """
    用纯 Python for 循环手写向量点积 (Manual dot product using a for loop).

    Args:
        a (ndarray (n,)): 输入向量 a
        b (ndarray (n,)): 与 a 同长度的输入向量 b
    Returns:
        x (scalar): 点积结果
    """
    x = 0  # 初始化累加器 x 为 0
    for i in range(a.shape[0]):  # a.shape 是元组 (n,), a.shape[0] 取出第 0 维的长度 n
        x = x + a[i] * b[i]  # 累加第 i 个元素的乘积 a[i] * b[i]
    return x  # 返回最终点积标量


def section_3_4_6_dot_product():
    print_header("3.4.6 Vector Dot Product (向量点积)")

    a = np.array([1, 2, 3, 4])  # 向量 a
    b = np.array([-1, 4, 3, 2])  # 向量 b
    # 手动验证: 1*(-1) + 2*4 + 3*3 + 4*2 = -1 + 8 + 9 + 8 = 24
    print(f"my_dot(a, b) = {my_dot(a, b)}")

    # 使用 NumPy 内置的 np.dot(a, b) 计算点积
    c = np.dot(a, b)
    # 注意: 标量 c 是 0 维 NumPy 数值, 它的 .shape 是空元组 () (不是没有 tuple, 而是 0-D 空元组)
    print(f"np.dot(a, b) = {c}, shape = {c.shape}")

    # 点积满足交换律 (commutative): a · b == b · a
    c = np.dot(b, a)
    print(f"np.dot(b, a) = {c}, shape = {c.shape}")


# ============================================================================
# 3.4.7 The Need for Speed: Vectorization vs For Loop (向量化速度对比)
# 核心概念:
#   - Vectorization (向量化): 用 np.dot 代替 Python for 循环
#   - 底层利用 C 语言实现 + CPU/GPU 的 SIMD (单指令多数据并行), 速度可快几百到上千倍
# ============================================================================
def section_3_4_7_speed_comparison():
    print_header("3.4.7 The Need for Speed (向量化 vs for 循环速度对比)")

    np.random.seed(1)  # 固定随机数种子, 保证每次运行生成的随机数据一致
    a = np.random.rand(10000000)  # 生成 1000 万 (1e7) 个随机浮点数的超大向量 a
    b = np.random.rand(10000000)  # 生成 1000 万 (1e7) 个随机浮点数的超大向量 b

    # --- 1. 测试向量化版本 np.dot ---
    tic = time.time()  # 记录开始时间戳 (单位: 秒)
    c = np.dot(a, b)  # 用 NumPy 向量化点积计算 1000 万次乘加
    toc = time.time()  # 记录结束时间戳 (单位: 秒)

    print(f"np.dot(a, b) = {c:.4f}")  # :.4f 表示保留 4 位小数
    vec_ms = 1000 * (toc - tic)  # 秒转毫秒 (ms)
    print(f"Vectorized version duration (向量化耗时): {vec_ms:.4f} ms")

    # --- 2. 测试纯 Python for 循环版本 my_dot ---
    tic = time.time()  # 记录开始时间
    c = my_dot(a, b)  # 用 Python for 循环逐个相乘累加 1000 万次
    toc = time.time()  # 记录结束时间

    print(f"my_dot(a, b) = {c:.4f}")
    loop_ms = 1000 * (toc - tic)  # 秒转毫秒 (ms)
    print(f"Loop version duration       (循环耗时)  : {loop_ms:.4f} ms")
    if vec_ms > 0:
        print(f"Speedup (加速比): np.dot 比 for 循环快了约 {loop_ms / vec_ms:.1f} 倍!")

    # 释放占用的大数组内存 (1000万 float64 ≈ 80MB/个)
    del a
    del b


# ============================================================================
# 3.4.8 Vector-Vector Operations in Course 1 (课程中最常见的写法)
# 核心概念:
#   - 训练集 X 通常是 2-D 矩阵, shape 为 (m, n): m 个样本 (行), n 个特征 (列)
#   - 参数 w 是 1-D 向量, shape 为 (n,)
#   - 取出第 i 个样本 X[i], 它的 shape 是 (n,) (1-D 向量), 刚好可以和 w 做 np.dot(X[i], w)
# ============================================================================
def section_3_4_8_course1_pattern():
    print_header("3.4.8 Course 1 Common Pattern (取出矩阵一行与 w 做点积)")

    # X 是 4 行 1 列的二维矩阵 (4 个样本, 每个样本 1 个特征), shape = (4, 1)
    X = np.array([[1], [2], [3], [4]])
    # w 是只有 1 个元素的 1-D 向量 (对应 1 个特征的权重), shape = (1,)
    w = np.array([2])
    # X[1] 取出索引为 1 的那一行 -> 1-D 向量 [2], 与 w=[2] 做点积得标量 4
    c = np.dot(X[1], w)

    print(f"X.shape    = {X.shape}  (4 rows / samples, 1 col / feature)")
    print(f"X[1]       = {X[1]}, X[1].shape = {X[1].shape}  (取出一行变成 1-D 向量)")
    print(f"w          = {w}, w.shape    = {w.shape}  (1-D 权重向量)")
    print(f"c          = {c}, c.shape    = {c.shape}  (点积结果是标量 0-D)")


# ============================================================================
# 4.3 Matrix Creation (创建 2-D 矩阵)
# 核心概念:
#   - Matrix (矩阵) = 2-D array (二维数组), 索引方式是 [row, col] (先行后列)
#   - shape = (m, n): 第 1 个数 m 是行数 (rows), 第 2 个数 n 是列数 (columns)
#   - 纠正一个常见误区: shape 里的数字表示 "每一维有多长 (有几行, 有几列)", 不是 "第几行"!
#     而 shape 元组里有几个数字, 就代表是几维数组 (例如 (3, 2) 有 2 个数 -> 2-D).
# ============================================================================
def section_4_3_matrix_creation():
    print_header("4.3 Matrix Creation (创建二维矩阵)")

    # 传入元组 (1, 5): 创建 1 行 5 列的全 0 矩阵 (注意双层中括号 [[]])
    a = np.zeros((1, 5))
    print(f"np.zeros((1, 5)) -> shape = {a.shape}, a =\n{a}")

    # 传入元组 (2, 1): 创建 2 行 1 列的全 0 矩阵 (列向量形式)
    a = np.zeros((2, 1))
    print(f"np.zeros((2, 1)) -> shape = {a.shape}, a =\n{a}")

    # 传入元组 (1, 1): 创建 1 行 1 列的随机矩阵 (虽然只有 1 个数, 但它是 2-D)
    a = np.random.random_sample((1, 1))
    print(f"random_sample((1, 1)) -> shape = {a.shape}, a =\n{a}")

    # 手动创建 1 行 3 列矩阵: 外层 [] 是行集合, 内层 [5, 4, 3] 是第 0 行
    a = np.array([[5, 4, 3]])
    print(f"np.array([[5, 4, 3]]) -> shape = {a.shape}, a =\n{a}")

    # 手动创建 3 行 1 列矩阵: 每一行写成一个子列表, 视觉上更直观
    a = np.array(
        [
            [5],  # 第 0 行 (row 0)
            [4],  # 第 1 行 (row 1)
            [3],  # 第 2 行 (row 2)
        ]
    )
    print(f"3x1 matrix -> shape = {a.shape}, a =\n{a}")


# ============================================================================
# 4.4.1 Matrix Indexing & Reshape (矩阵索引与重塑形状)
# 核心概念:
#   - reshape(rows, cols): 在总元素个数不变的前提下, 改变数组的形状
#   - 参数 -1 表示 "让 NumPy 自动推算这一维的长度" (total_size // other_dim)
#   - a[row, col] 取单个元素 (返回 scalar); a[row] 取一整行 (返回 1-D vector)
# ============================================================================
def section_4_4_1_matrix_indexing():
    print_header("4.4.1 Matrix Indexing & Reshape (矩阵索引与 reshape)")

    # 先用 np.arange(6) 生成 [0, 1, 2, 3, 4, 5] (共 6 个元素)
    # 再 .reshape(-1, 2): 指定 2 列, 行数写 -1 让 NumPy 自动算 6 / 2 = 3 行 -> 等价于 reshape(3, 2)
    a = np.arange(6).reshape(-1, 2)
    print(f"a.shape = {a.shape} (3 行 2 列)\na =\n{a}")

    # a[2, 0]: 取第 2 行, 第 0 列的元素 (索引从 0 开始, 即第 3 行第 1 列 -> 4)
    # 结果是单个标量 (scalar), shape 为 ()
    print(
        f"\na[2, 0] = {a[2, 0]}, shape = {a[2, 0].shape}, "
        f"type = {type(a[2, 0])}  # 取单个元素返回标量"
    )

    # a[2]: 只写一个下标, 表示取第 2 整行 -> [4, 5]
    # 注意: 结果降维成 1-D array, shape = (2,) (有 1 个数字说明是 1 维, 数字 2 说明该行有 2 个元素)
    print(
        f"a[2]    = {a[2]}, shape = {a[2].shape}, "
        f"type = {type(a[2])}  # 取一整行返回 1-D 向量"
    )


# ============================================================================
# 4.4.2 Matrix Slicing (矩阵二维切片)
# 核心概念:
#   - 逗号左边管 "行" (row), 逗号右边管 "列" (column): a[row_slice, col_slice]
#   - 单独的冒号 : 表示 "全选该维度的所有元素"
#   - 如果行用单个数字 (如 0 或 1), 结果会降为 1-D; 如果行和列都是切片 (如 :, 2:7:1), 结果保持 2-D
# ============================================================================
def section_4_4_2_matrix_slicing():
    print_header("4.4.2 Matrix Slicing (矩阵二维切片)")

    # 生成 0~19 共 20 个数, reshape(-1, 10) 自动变成 2 行 10 列
    a = np.arange(20).reshape(-1, 10)
    print(f"a (shape={a.shape}) =\n{a}")

    # 第 0 行 (单个数字 -> 降维成 1-D), 列取索引 2~6 步长 1 -> [2, 3, 4, 5, 6]
    print("\na[0, 2:7:1] =", a[0, 2:7:1], " shape =", a[0, 2:7:1].shape, " (1-D array)")

    # 所有行 (:), 列取索引 2~6 步长 1 -> 保留二维结构, shape = (2, 5)
    print(
        "\na[:, 2:7:1] =\n", a[:, 2:7:1], " shape =", a[:, 2:7:1].shape, " (2-D array)"
    )

    # 所有行, 所有列 -> 整个矩阵本身, shape = (2, 10)
    print("\na[:, :] =\n", a[:, :], " shape =", a[:, :].shape)

    # 第 1 行, 所有列 -> 非常常用的写法, 返回 1-D 向量 (shape=(10,))
    print("\na[1, :] =", a[1, :], " shape =", a[1, :].shape, " (1-D array)")

    # 只写行号 a[1] 与 a[1, :] 完全等价, 都表示取第 1 整行
    print("a[1]    =", a[1], " shape =", a[1].shape, " (与 a[1, :] 等价)")

    # 所有行, 第 0 列 -> 取出一整列 [0, 10] (注意: 列用了单个数字 0, 所以结果也是 1-D, shape=(2,))
    print("a[:, 0] =", a[:, 0], " shape =", a[:, 0].shape, " (取第 0 列)")


if __name__ == "__main__":
    # 按顺序运行全部教学章节 (不需要看的章节可以直接在行首加 # 注释掉)
    section_3_3_vector_creation()
    section_3_4_1_indexing()
    section_3_4_2_slicing()
    section_3_4_3_single_vector_ops()
    section_3_4_4_vector_vector_ops()
    section_3_4_5_scalar_vector_ops()
    section_3_4_6_dot_product()
    section_3_4_7_speed_comparison()
    section_3_4_8_course1_pattern()
    section_4_3_matrix_creation()
    section_4_4_1_matrix_indexing()
    section_4_4_2_matrix_slicing()
