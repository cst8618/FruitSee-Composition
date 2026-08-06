# -*- coding: utf-8 -*-
"""PCR（主成分回归）模型模块

基于IDLE版本的PCR回归实现，使用PCA降维后接线性回归。
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


class PCRModel:
    """主成分回归（Principal Component Regression）模型

    先使用PCA对光谱数据进行降维，再使用线性回归进行糖含量预测。
    适用于高维光谱数据的回归分析。

    Attributes:
        n_components: PCA主成分数量
        pca: PCA降维器实例
        model: 线性回归模型实例
        is_fitted: 模型是否已训练
    """

    def __init__(self, n_components=15):
        """初始化PCR模型

        Args:
            n_components: PCA主成分数量，默认15
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.model = LinearRegression()
        self.is_fitted = False

    def fit(self, X_train, y_train):
        """训练PCR模型

        Args:
            X_train: 训练集特征矩阵，shape (n_samples, n_features)
            y_train: 训练集目标值，shape (n_samples,) 或 (n_samples, 1)

        Returns:
            self: 训练后的模型实例
        """
        # PCA降维
        X_train_pca = self.pca.fit_transform(X_train)
        # 线性回归训练
        self.model.fit(X_train_pca, y_train)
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
        X_pca = self.pca.transform(X)
        return self.model.predict(X_pca)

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

    def get_explained_variance_ratio(self):
        """获取PCA各主成分的方差解释比例

        Returns:
            numpy.ndarray: 各主成分的方差解释比例

        Raises:
            RuntimeError: 如果模型尚未训练
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用 fit() 方法")
        return self.pca.explained_variance_ratio_

    def get_cumulative_variance_ratio(self):
        """获取PCA累计方差解释比例

        Returns:
            numpy.ndarray: 累计方差解释比例

        Raises:
            RuntimeError: 如果模型尚未训练
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用 fit() 方法")
        return np.cumsum(self.pca.explained_variance_ratio_)