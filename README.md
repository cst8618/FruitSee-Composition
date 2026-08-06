# FruitSee-Composition -- 番茄成分检测系统

基于光谱数据的番茄糖含量检测软件，集成了 PCR（主成分回归）和 PLS（偏最小二乘回归）两种回归模型，提供图形化界面进行数据导入、模型训练和结果可视化。

## 功能特点

- 支持导入光谱数据（Excel）和糖含量数据（Excel）
- 数据在 pandastable 表格中直观展示
- 同时支持 PCR（主成分回归）和 PLS（偏最小二乘回归）两种模型
- 训练集/测试集划分（默认 80/20）
- RMSE 误差计算与展示
- 训练集和测试集预测值与真实值对比图
- 中文字体支持（SimHei）

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行方式

```bash
python main.py
```

## 使用说明

1. 点击"导入光谱数据"按钮，选择光谱数据的 Excel 文件
2. 点击"导入糖含量数据"按钮，选择糖含量数据的 Excel 文件
3. 在"选择模型"下拉框中选择 PCR 或 PLS
4. 点击"开始训练"按钮执行模型训练
5. 查看训练集和测试集的预测结果对比图及 RMSE 值

## 项目结构

```
FruitSee-Composition/
├── README.md
├── requirements.txt
├── .gitignore
├── setup.py
├── main.py
├── fruitsee_composition/
│   ├── __init__.py
│   ├── pcr_model.py
│   ├── pls_model.py
│   ├── data_io.py
│   ├── preprocessing.py
│   └── visualization.py
└── gui/
    ├── __init__.py
    └── main_window.py
```

## 技术说明

- **PCR 模型**：先使用 PCA 降维，再使用线性回归进行预测
- **PLS 模型**：偏最小二乘回归，同时考虑自变量和因变量的降维
- 数据预处理包括 MinMaxScaler 归一化和 SimpleImputer 缺失值填充

## 许可证

本项目仅供学术研究使用。