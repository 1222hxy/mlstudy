import matplotlib.pyplot as plt
import numpy as np

x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])


print(x_train.shape)
print(y_train.shape)



print(f"x_train = {x_train}")
print(f"y_train = {y_train}")


def compute_model_output(x, w, b):
    """
    Computes the prediction of a linear model
    Args:
      x (ndarray (m,)): Data, m examples 
      w,b (scalar)    : model parameters  
    Returns
      f_wb (ndarray (m,)): model prediction
    """
    m = x.shape[0] #number of data set 
    f_wb = np.zeros(m) # 全0数组 长度为m  创建好容器  
    for i in range(m): #m次循环
        f_wb[i] = w * x[i] + b #每次循环 都计算新元素F_wb 
        
    return f_wb

w = 200
b = 100

tmp_f_wb = compute_model_output(x_train, w, b)


"""
没有显式创建画布对象，也没有把每次绘图的返回值赋给变量，却依然能将它们画在一起。
这是因为 pyplot 会自动维护当前的画布Figure和绘图区Axes。后续的绘图操作默认作用于当前绘图区。

"""
# Plot our model prediction 画线 连点成线
plt.plot(x_train, tmp_f_wb, c='b',label='Our Prediction') # x轴 y轴 c=b (颜色=blue) label 图例名称

# Plot the data points 画散点
plt.scatter(x_train, y_train, marker='x', c='r',label='Actual Values') #画散点 x号为数据点 c=r 颜色为红色 图例名称

# Set the title
plt.title("Housing Prices")
# Set the y-axis label
plt.ylabel('Price (in 1000s of dollars)')
# Set the x-axis label
plt.xlabel('Size (1000 sqft)')
# 设置图例
plt.legend()

plt.show()


