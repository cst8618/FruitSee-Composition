# -*- coding: utf-8 -*-
"""数据加载模块

负责读取光谱数据和糖含量数据的Excel文件。
"""

import pandas as pd
from typing import Optional, Tuple


def load_spectral_data(file_path: str) -> pd.DataFrame:
    """加载光谱数据Excel文件

    读取光谱数据并将列名重新编号为数字字符串。

    Args:
        file_path: 光谱数据Excel文件路径

    Returns:
        pd.DataFrame: 光谱数据DataFrame，列名为数字字符串

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件格式不正确
        Exception: 读取过程中的其他错误
    """
    try:
        data = pd.read_excel(file_path)
        # 将列名重新编号为数字字符串，与原始代码保持一致
        data.columns = [str(i) for i in range(1, data.shape[1] + 1)]
        return data
    except FileNotFoundError:
        raise FileNotFoundError(f"光谱数据文件不存在: {file_path}")
    except ValueError as e:
        raise ValueError(f"光谱数据文件格式不正确: {e}")
    except Exception as e:
        raise Exception(f"读取光谱数据时发生错误: {e}")


def load_sugar_data(file_path: str) -> pd.DataFrame:
    """加载糖含量数据Excel文件

    读取糖含量数据并将列名重新编号为数字字符串。

    Args:
        file_path: 糖含量数据Excel文件路径

    Returns:
        pd.DataFrame: 糖含量数据DataFrame，列名为数字字符串

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件格式不正确
        Exception: 读取过程中的其他错误
    """
    try:
        data = pd.read_excel(file_path)
        # 将列名重新编号为数字字符串，与原始代码保持一致
        data.columns = [str(i) for i in range(1, data.shape[1] + 1)]
        return data
    except FileNotFoundError:
        raise FileNotFoundError(f"糖含量数据文件不存在: {file_path}")
    except ValueError as e:
        raise ValueError(f"糖含量数据文件格式不正确: {e}")
    except Exception as e:
        raise Exception(f"读取糖含量数据时发生错误: {e}")


def load_data_pair(
    spectral_path: str, sugar_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """同时加载光谱数据和糖含量数据

    Args:
        spectral_path: 光谱数据文件路径
        sugar_path: 糖含量数据文件路径

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (光谱数据, 糖含量数据)

    Raises:
        Exception: 读取过程中的错误
    """
    spectral_data = load_spectral_data(spectral_path)
    sugar_data = load_sugar_data(sugar_path)
    return spectral_data, sugar_data


def validate_data_compatibility(
    spectral_data: pd.DataFrame, sugar_data: pd.DataFrame
) -> bool:
    """验证光谱数据和糖含量数据的兼容性

    检查数据维度是否匹配，确保可以进行回归分析。

    Args:
        spectral_data: 光谱数据DataFrame
        sugar_data: 糖含量数据DataFrame

    Returns:
        bool: 数据兼容性是否通过

    Raises:
        ValueError: 数据维度不兼容
    """
    if spectral_data.shape[0] != sugar_data.shape[0]:
        raise ValueError(
            f"数据维度不匹配: 光谱数据有 {spectral_data.shape[0]} 行, "
            f"糖含量数据有 {sugar_data.shape[0]} 行"
        )
    return True