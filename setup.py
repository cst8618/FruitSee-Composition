# -*- coding: utf-8 -*-
"""FruitSee-Composition 番茄成分检测系统安装配置"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="fruitsee-composition",
    version="1.0.0",
    author="FruitSee Team",
    description="番茄糖含量光谱检测系统 - 基于PCR和PLS回归模型",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/fruitsee/composition",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "matplotlib>=3.5.0",
        "scikit-learn>=1.0.0",
        "pandastable>=0.13.0",
    ],
    entry_points={
        "console_scripts": [
            "fruitsee-composition=main:main",
        ],
    },
)