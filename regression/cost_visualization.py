"""普通 Python 绘图窗口：拖动滑块、点击等高线、旋转三维图。"""

from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

from cost_func import compute_cost, compute_regression_prediction
from lab_utils_uni import plt_stationary, plt_update_onclick


class CostVisualization:
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.fig, self.axes, items = plt_stationary(x, y)
        self.fig.set_size_inches(10, 9)
        self.fig.subplots_adjust(bottom=0.24, top=0.90, hspace=0.45)
        self.fig.canvas.manager.set_window_title("Linear Regression - Cost")
        self.plot_updater = plt_update_onclick(self.fig, self.axes, x, y, items)
        # 统一处理点击和滑块，保持两边参数一致。
        self.fig.canvas.mpl_disconnect(self.plot_updater.cid)

        self.w_slider = Slider(
            self.fig.add_axes([0.20, 0.13, 0.58, 0.025]),
            "w", -100, 500, valinit=200, valfmt="%1.1f",
        )
        self.b_slider = Slider(
            self.fig.add_axes([0.20, 0.08, 0.58, 0.025]),
            "b", -250, 350, valinit=100, valfmt="%1.1f",
        )
        self.reset_button = Button(self.fig.add_axes([0.83, 0.08, 0.12, 0.06]), "Reset")
        self.w_slider.on_changed(self.update)
        self.b_slider.on_changed(self.update)
        self.reset_button.on_clicked(self.reset)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.text(
            0.5, 0.025,
            "Drag w / b sliders | Click the contour plot | Drag the 3D plot to rotate",
            ha="center", fontsize=10,
        )
        self.update()

    def update(self, _=None):
        w, b = self.w_slider.val, self.b_slider.val
        event = SimpleNamespace(inaxes=self.axes[1], xdata=w, ydata=b)
        self.plot_updater(event)
        # 标题中的代价使用你在 cost_func.py 里写的函数计算。
        prediction = compute_regression_prediction(self.x, w, b)
        cost = compute_cost(self.x, self.y, prediction)
        self.fig.suptitle(f"w = {w:.1f}    b = {b:.1f}    Cost = {cost:,.2f}", fontsize=14)
        self.fig.canvas.draw_idle()

    def set_parameters(self, w, b):
        # 暂停回调，两个参数都更新完成后再重画。
        for slider, value in ((self.w_slider, w), (self.b_slider, b)):
            slider.eventson = False
            try:
                slider.set_val(value)
            finally:
                slider.eventson = True
        self.update()

    def on_click(self, event):
        if event.inaxes is not self.axes[1] or event.button != 1:
            return
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar and toolbar.mode:
            return
        if event.xdata is not None and event.ydata is not None:
            self.set_parameters(event.xdata, event.ydata)

    def reset(self, _=None):
        self.set_parameters(200, 100)


def main(x=None, y=None):
    # 使用独立窗口，即使从 VS Code 的交互环境启动也能操作。
    plt.switch_backend("TkAgg")
    if x is None:
        x = np.array([1.0, 2.0])
    if y is None:
        y = np.array([300.0, 500.0])
    app = CostVisualization(x, y)
    plt.show()
    return app


if __name__ == "__main__":
    main()
