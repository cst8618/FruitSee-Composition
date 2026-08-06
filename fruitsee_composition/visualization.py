# -*- coding: utf-8 -*-
"""可视化模块

提供Matplotlib与tkinter集成的绘图功能，支持中文显示。
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from typing import Optional, Tuple


def setup_chinese_font():
    """设置matplotlib中文字体支持

    使用SimHei字体以支持中文显示，并设置负号正常显示。
    """
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_spectral_curves(
    ax: plt.Axes,
    data: np.ndarray,
    title: str = "光谱数据",
    xlabel: str = "光谱数据点",
    ylabel: str = "波长",
    ylim: Optional[Tuple[float, float]] = (0, 2.5),
) -> None:
    """绘制光谱数据曲线

    在指定的Axes对象上绘制多条光谱曲线。

    Args:
        ax: matplotlib Axes对象
        data: 光谱数据，shape (n_samples, n_features)
        title: 图表标题
        xlabel: x轴标签
        ylabel: y轴标签
        ylim: y轴范围
    """
    ax.clear()
    n_samples = data.shape[0]
    for i in range(n_samples):
        ax.plot(np.arange(data.shape[1]), data[i, :])
    ax.set_xlim(0, data.shape[1] - 1)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_sugar_bar(
    ax: plt.Axes,
    data: np.ndarray,
    title: str = "含糖量数据均值柱状图",
    xlabel: str = "样本",
    ylabel: str = "均值",
) -> None:
    """绘制糖含量数据均值柱状图

    Args:
        ax: matplotlib Axes对象
        data: 糖含量数据，shape (n_samples, n_targets)
        title: 图表标题
        xlabel: x轴标签
        ylabel: y轴标签
    """
    ax.clear()
    mean_values = np.mean(data, axis=1)
    ax.bar(np.arange(len(mean_values)), mean_values)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_prediction_comparison(
    ax: plt.Axes,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rmse: float,
    dataset_name: str = "训练集",
) -> None:
    """绘制预测值与真实值对比图

    Args:
        ax: matplotlib Axes对象
        y_true: 真实值
        y_pred: 预测值
        rmse: 均方根误差
        dataset_name: 数据集名称（如"训练集"或"测试集"）
    """
    ax.clear()
    ax.plot(y_true, "r-*", label="真实值")
    ax.plot(y_pred, "b-o", label="预测值")
    ax.set_title(f"{dataset_name}预测结果对比 (RMSE={rmse:.3f})")
    ax.legend()


def create_figure_canvas(
    figure: plt.Figure, master, pack_side: str = "top", **pack_kwargs
) -> FigureCanvasTkAgg:
    """创建与tkinter集成的matplotlib画布

    Args:
        figure: matplotlib Figure对象
        master: tkinter父组件
        pack_side: pack布局的side参数
        **pack_kwargs: pack布局的其他参数

    Returns:
        FigureCanvasTkAgg: 绑定了tkinter的matplotlib画布
    """
    canvas = FigureCanvasTkAgg(figure, master=master)
    canvas.draw()
    canvas.get_tk_widget().pack(side=pack_side, **pack_kwargs)
    return canvas