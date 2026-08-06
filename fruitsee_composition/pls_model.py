# -*- coding: utf-8 -*-
"""PLS（偏最小二乘回归）模型模块

基于PyCharm版本的PLS回归实现，使用sklearn的PLSRegression进行回归分析。
"""

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error


class PLSModel:
    """偏最小二乘回归（Partial Least Squares Regression）模型

    同时考虑自变量和因变量的降维，在光谱数据分析中通常比PCR表现更好。

    Attributes:
        n_components: PLS主成分数量
        model: PLS回归模型实例
        is_fitted: 模型是否已训练
    """

    def __init__(self, n_components=15):
        """初始化PLS模型

        Args:
            n_components: PLS主成分数量，默认15
        """
        self.n_components = n_components
        self.model = PLSRegression(n_components=n_components)
        self.is_fitted = False

    def fit(self, X_train, y_train):
        """训练PLS模型

        Args:
            X_train: 训练集特征矩阵，shape (n_samples, n_features)
            y_train: 训练集目标值，shape (n_samples,) 或 (n_samples, n_targets)

        Returns:
            self: 训练后的模型实例
        """
        # 确保y_train是2D数组
        if y_train.ndim == 1:
            y_train = y_train.reshape(-1, 1)
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, X):
        """使用模型进行预测

        Args:
            X: 特征矩阵，shape (n_samples, n_features)

        Returns:
            y_pred: 预测值数组

        Raises:
            RuntimeError: 如果模型尚未训练
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用 fit() 方法")
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        """评估模型性能

        Args:
            X_test: 测试集特征矩阵
            y_test: 测试集真实值

        Returns:
            dict: 包含 RMSE 和 MSE 的评估结果字典

        Raises:
            RuntimeError: 如果模型尚未训练
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用 fit() 方法")
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        return {
            "mse": mse,
            "rmse": rmse,
            "y_pred": y_pred,
            "y_test": y_test,
        }

    def get_x_scores(self):
        """获取X得分矩阵

        Returns:
            numpy.ndarray: X得分矩阵

        Raises:
            RuntimeError: 如果模型尚未训练
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用 fit() 方法")
        return self.model.x_scores_

    def get_x_loadings(self):
        """获取X载荷矩阵

        Returns:
            numpy.ndarray: X载荷矩阵

        Raises:
            RuntimeError: 如果模型尚未训练
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用 fit() 方法")
        return self.model.x_loadings_