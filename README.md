# PI-FRC · Noisy positive and unlabeled classification

**[学生交接说明 · 全文重写、逐图重画和实验复核](HANDOFF.md)**


## 先确认你要复现哪一版

本仓库对应未知类别比例、共享截点的 PI-FRC 稿件。测试结果来自同组同分校正梯度改为组内平均后，对原入选参数重新训练的版本。图 4 保留修订前的验证网格，图 5(a) 比较两个实现的算子耗时。后续扩大搜索范围的实验不在这里。请先核对手头稿件的表号和实验设置。

- 要重画图 1 至图 5，请使用 [figures](figures/README.md)。除两个教学示意图外，输入是逐次评分、验证记录、调用计时及训练目标值。安装依赖后可离线绘制。
- 要验证训练和评分，请使用 [PI-FRC-Sonar](PI-FRC-Sonar/README.md)。只提供 Sonar 在 20% 正组污染下的五次固定划分，覆盖表 1 的一个设置，不能据此复现八个库的全部比较。
- Sonar 来自 Terry Sejnowski 与 R. Gorman 的 [UCI 原始数据](https://doi.org/10.24432/C5T01Q)。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 适用于这份来源数据，处理说明见[数据出处](PI-FRC-Sonar/README.md#数据出处)。请保留作者、来源、许可和变更说明。此处未为代码、论文或其他实验材料另行授予许可，各依赖沿用其自身许可。

## Check the population identity with tied scores

Run [`python check_score_ties.py`](check_score_ties.py) with Python 3.9 or later. This standalone example uses rational arithmetic on constructed finite distributions. It checks the raw and smoothed areas and their removed portions separately for all 21,600 combinations. At a jump, both CDFs move along the same segment parameter. A cut at an atom uses its right endpoint. This convention gives tied pairs half credit. The check concerns exact population mixtures. It does not evaluate a fitted classifier or its gradient.

## Train PI-FRC on one small dataset

[中文说明、五组参数和数据出处](PI-FRC-Sonar/README.md) · [Sonar example](PI-FRC-Sonar/)

This CPU example covers one row of Table 1 at 20% contamination. It uses the shared cut without a class prior and the permutation-symmetric treatment of tied scores. It trains from the two observed groups and uses a separate clean validation set to choose the epoch. The per-split hyperparameters are supplied. The example does not rerun the configuration search.

Use Python 3.13 in a separate environment. From this repository root, run the following commands with a fresh output directory.

~~~bash
python -m pip install -r PI-FRC-Sonar/requirements.txt
python PI-FRC-Sonar/check.py
python PI-FRC-Sonar/sonar.py fit --out sonar-check
python PI-FRC-Sonar/sonar.py score --out sonar-check
~~~

The five fixed splits give mean AP 70.21% and ROC-AUC 64.98% on the reference CPU setup. The scoring command verifies all five runs. No other training dataset is included. This example is derived from [UCI Sonar](https://doi.org/10.24432/C5T01Q) by Terry Sejnowski and R. Gorman under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [data notes](PI-FRC-Sonar/README.md) for the transformations.

## Reproduce the figures

[绘图代码、数据和中文说明](figures/README.md) · [Plotting inputs and Python scripts](figures/)

Use a separate Python environment for the plotting dependencies. From the repository root, run

~~~bash
python -m pip install -r figures/requirements.txt
python figures/reproduce.py --out plots
~~~


This package reproduces the manuscript figures from their recorded inputs and editable illustrations.
