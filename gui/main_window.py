# -*- coding: utf-8 -*-
"""主窗口GUI模块

集成了PCR和PLS两种模型的Tkinter图形界面，支持数据导入、模型选择、
训练执行和结果可视化。整合了IDLE版本（PCR）和PyCharm版本（PLS）的功能。
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from pandastable import Table

from fruitsee_composition.data_io import load_spectral_data, load_sugar_data
from fruitsee_composition.preprocessing import preprocess_data
from fruitsee_composition.pcr_model import PCRModel
from fruitsee_composition.pls_model import PLSModel
from fruitsee_composition.visualization import (
    setup_chinese_font,
    plot_spectral_curves,
    plot_sugar_bar,
    plot_prediction_comparison,
    create_figure_canvas,
)

# 设置中文字体
setup_chinese_font()


class CompositionApp:
    """番茄成分检测主窗口应用程序

    整合了PCR和PLS两种回归模型，提供完整的数据导入、训练和可视化流程。
    """

    def __init__(self, root: tk.Tk):
        """初始化主窗口

        Args:
            root: tkinter根窗口
        """
        self.root = root
        self.root.title("番茄成分检测系统 - PCR / PLS 回归训练与可视化")
        self.root.geometry("1400x900")

        # 数据存储
        self.light_data = None  # 光谱数据
        self.sugar_data = None  # 糖含量数据

        # 表格控件引用
        self.table_light = None
        self.table_sugar = None

        # 构建界面
        self._build_ui()

    def _build_ui(self):
        """构建完整的用户界面布局"""
        # 主框架
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

        # 标题栏
        self.title_label = tk.Label(
            self.main_frame,
            text="番茄成分检测系统 - PCR / PLS 回归训练与可视化",
            font=("Arial", 18, "bold"),
            bg="#E0F2F1",
            padx=10,
            pady=10,
        )
        self.title_label.pack(pady=10)

        # 数据和图表框架（整体布局框架）
        self.data_chart_frame = tk.Frame(self.main_frame)
        self.data_chart_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)

        # --- 左侧：含糖量数据 ---
        self.sugar_chart_frame = tk.Frame(self.data_chart_frame)
        self.sugar_chart_frame.pack(
            side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=False
        )

        self.fig_data_sugar, self.ax_data_sugar = plt.subplots(figsize=(5, 3))
        self.fig_data_sugar.tight_layout()
        self.canvas_data_sugar = create_figure_canvas(
            self.fig_data_sugar, self.sugar_chart_frame, padx=5, pady=5
        )

        self.table_title_sugar = tk.Label(
            self.sugar_chart_frame, text="含糖量数据", font=("Arial", 12, "bold")
        )
        self.table_title_sugar.pack(pady=5)

        self.table_frame_sugar = tk.Frame(self.sugar_chart_frame)
        self.table_frame_sugar.pack()

        # --- 中间：光谱数据 ---
        self.light_chart_frame = tk.Frame(self.data_chart_frame)
        self.light_chart_frame.pack(
            side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True
        )

        self.fig_data_light, self.ax_data_light = plt.subplots(figsize=(5, 3))
        self.fig_data_light.tight_layout()
        self.canvas_data_light = create_figure_canvas(
            self.fig_data_light, self.light_chart_frame, padx=5, pady=5
        )

        self.table_title_light = tk.Label(
            self.light_chart_frame, text="光谱数据", font=("Arial", 12, "bold")
        )
        self.table_title_light.pack(pady=5)

        self.table_frame_light = tk.Frame(self.light_chart_frame)
        self.table_frame_light.pack()

        # --- 按钮框架 ---
        self.button_frame = tk.Frame(self.main_frame)
        self.button_frame.pack(pady=10)

        button_font = ("Arial", 11)
        button_padx = 15
        button_pady = 8

        self.import_light_button = tk.Button(
            self.button_frame,
            text="导入光谱数据",
            font=button_font,
            padx=button_padx,
            pady=button_pady,
            command=self.import_light_data,
            bg="#81C784",
        )
        self.import_light_button.grid(row=0, column=0, padx=8)

        self.import_sugar_button = tk.Button(
            self.button_frame,
            text="导入糖含量数据",
            font=button_font,
            padx=button_padx,
            pady=button_pady,
            command=self.import_sugar_data,
            bg="#81C784",
        )
        self.import_sugar_button.grid(row=0, column=1, padx=8)

        # 模型选择下拉框
        self.model_label = tk.Label(
            self.button_frame, text="选择模型:", font=("Arial", 11)
        )
        self.model_label.grid(row=0, column=2, padx=5)

        self.model_var = tk.StringVar(value="PCR")
        self.model_combo = ttk.Combobox(
            self.button_frame,
            textvariable=self.model_var,
            values=["PCR", "PLS"],
            state="readonly",
            width=8,
            font=("Arial", 11),
        )
        self.model_combo.grid(row=0, column=3, padx=5)

        self.start_training_button = tk.Button(
            self.button_frame,
            text="开始训练",
            font=button_font,
            padx=button_padx,
            pady=button_pady,
            command=self.train_and_visualize,
            bg="#4CAF50",
            fg="white",
        )
        self.start_training_button.grid(row=0, column=4, padx=8)

        # --- 右侧：训练结果图表 ---
        self.chart_frame = tk.Frame(
            self.main_frame, bg="white", width=800, height=400
        )
        self.chart_frame.pack(
            side=tk.BOTTOM, padx=20, pady=20, fill=tk.BOTH, expand=True
        )

        self.fig_train, self.ax_train = plt.subplots(1, 2, figsize=(12, 5))
        self.fig_train.tight_layout()
        self.canvas_train = create_figure_canvas(
            self.fig_train, self.chart_frame, fill=tk.BOTH, expand=1
        )

    def import_light_data(self):
        """导入光谱数据Excel文件并更新显示"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Excel files", "*.xlsx;*.xls")]
        )
        if not file_path:
            return

        try:
            self.light_data = load_spectral_data(file_path)
            messagebox.showinfo("导入成功", "光谱数据导入成功！")

            # 更新光谱数据图表
            plot_spectral_curves(
                self.ax_data_light,
                self.light_data.values,
                title="光谱数据",
                xlabel="光谱数据点",
                ylabel="波长",
            )
            self.canvas_data_light.draw()

            # 更新光谱数据表格
            if self.table_light:
                self.table_light.destroy()
            self.table_title_light.pack(pady=5)
            self.table_light = Table(
                self.table_frame_light, dataframe=self.light_data
            )
            self.table_light.show()

        except Exception as e:
            messagebox.showerror("导入失败", f"导入光谱数据时发生错误：{e}")

    def import_sugar_data(self):
        """导入糖含量数据Excel文件并更新显示"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Excel files", "*.xlsx;*.xls")]
        )
        if not file_path:
            return

        try:
            self.sugar_data = load_sugar_data(file_path)
            messagebox.showinfo("导入成功", "糖含量数据导入成功！")

            # 更新糖含量数据表格
            if self.table_sugar:
                self.table_sugar.destroy()
            self.table_title_sugar.pack(pady=5)
            self.table_sugar = Table(
                self.table_frame_sugar, dataframe=self.sugar_data
            )
            self.table_sugar.show()

            # 绘制含糖量数据柱状图
            plot_sugar_bar(
                self.ax_data_sugar,
                self.sugar_data.values,
                title="含糖量数据均值柱状图",
                xlabel="样本",
                ylabel="均值",
            )
            self.canvas_data_sugar.draw()

        except Exception as e:
            messagebox.showerror("导入失败", f"导入糖含量数据时发生错误：{e}")

    def train_and_visualize(self):
        """执行模型训练并展示结果

        根据用户选择的模型类型（PCR或PLS），执行数据预处理、
        模型训练和结果可视化。
        """
        if self.light_data is None or self.sugar_data is None:
            messagebox.showerror("数据未导入", "请先导入光谱数据和糖含量数据！")
            return

        try:
            X = self.light_data.values
            Y = self.sugar_data.values

            # 数据预处理
            X_train, X_test, Y_train, Y_test = preprocess_data(
                X, Y, test_size=0.2, random_state=0
            )

            model_type = self.model_var.get()

            if model_type == "PCR":
                # 使用PCR模型
                model = PCRModel(n_components=15)
                model.fit(X_train, Y_train)
                train_result = model.evaluate(X_train, Y_train)
                test_result = model.evaluate(X_test, Y_test)
            elif model_type == "PLS":
                # 使用PLS模型
                model = PLSModel(n_components=15)
                model.fit(X_train, Y_train)
                train_result = model.evaluate(X_train, Y_train)
                test_result = model.evaluate(X_test, Y_test)
            else:
                messagebox.showerror("模型错误", f"不支持的模型类型: {model_type}")
                return

            # 清空并绘制结果图表
            self.ax_train[0].clear()
            self.ax_train[1].clear()

            plot_prediction_comparison(
                self.ax_train[0],
                train_result["y_test"],
                train_result["y_pred"],
                train_result["rmse"],
                "训练集",
            )

            plot_prediction_comparison(
                self.ax_train[1],
                test_result["y_test"],
                test_result["y_pred"],
                test_result["rmse"],
                "测试集",
            )

            self.canvas_train.draw()

            # 显示结果摘要
            summary = (
                f"=== {model_type} 模型训练结果 ===\n"
                f"训练集 RMSE: {train_result['rmse']:.4f}\n"
                f"测试集 RMSE: {test_result['rmse']:.4f}\n"
                f"训练集 MSE:  {train_result['mse']:.4f}\n"
                f"测试集 MSE:  {test_result['mse']:.4f}"
            )
            messagebox.showinfo("训练完成", summary)

        except Exception as e:
            messagebox.showerror("训练失败", f"训练过程中发生错误：{e}")


def main():
    """启动番茄成分检测系统GUI"""
    root = tk.Tk()
    app = CompositionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()