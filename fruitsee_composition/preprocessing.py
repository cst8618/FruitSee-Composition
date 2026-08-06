# -*- coding: utf-8 -*-
"""数据预处理模块

提供MinMaxScaler归一化和SimpleImputer缺失值填充功能。
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from typing import Tuple


def preprocess_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 0,
    feature_range: Tuple[float, float] = (0, 1),
    impute_strategy: str = "mean",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """对光谱数据进行完整的预处理流程

    处理步骤：
    1. MinMaxScaler 归一化到指定范围
    2. SimpleImputer 填充缺失值（NaN）
    3. 训练集/测试集划分

    Args:
        X: 特征矩阵（光谱数据）
        y: 目标值（糖含量数据）
        test_size: 测试集比例，默认0.2
        random_state: 随机种子，默认0
        feature_range: 归一化范围，默认(0, 1)
        impute_strategy: 缺失值填充策略，默认'mean'

    Returns:
        Tuple: (X_train, X_test, y_train, y_test)
    """
    # 步骤1: MinMaxScaler归一化
    scaler = MinMaxScaler(feature_range=feature_range)
    X_scaled = scaler.fit_transform(X)

    # 步骤2: 缺失值填充
    imputer = SimpleImputer(strategy=impute_strategy)
    X_imputed = imputer.fit_transform(X_scaled)

    # 步骤3: 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test


def apply_scaler(X: np.ndarray, feature_range: Tuple[float, float] = (0, 1)) -> np.ndarray:
    """仅对数据进行MinMaxScaler归一化

    Args:
        X: 特征矩阵
        feature_range: 归一化范围

    Returns:
        np.ndarray: 归一化后的数据
    """
    scaler = MinMaxScaler(feature_range=feature_range)
    return scaler.fit_transform(X)


def apply_imputer(X: np.ndarray, strategy: str = "mean") -> np.ndarray:
    """仅对数据进行缺失值填充

    Args:
        X: 特征矩阵
        strategy: 填充策略（'mean', 'median', 'most_frequent', 'constant'）

    Returns:
        np.ndarray: 填充后的数据
    """
    imputer = SimpleImputer(strategy=strategy)
    return imputer.fit_transform(X)