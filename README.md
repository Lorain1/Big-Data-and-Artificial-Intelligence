# Big Data and Artificial Intelligence
## 大数据与人工智能课程实验项目

本仓库用于整理和展示《大数据与人工智能》课程的五项综合实验，涵盖工业过程预测、图像回归、股票价格区间预测、长尾图像分类和时间序列预测等任务。

项目围绕不同数据特征与预测目标，尝试了传统机器学习、迁移学习及深度学习方法，并通过基线比较、交叉验证和参数调整分析模型表现。仓库保留了各阶段具有代表性的代码及部分实验结果。

## 1. Experiments

| 实验 | 研究任务 | 主要方法 |
|---|---|---|
| Experiment 01 | 工业生产过程双目标预测 | 特征工程、时间窗口统计、CatBoost |
| Experiment 02 | 针刺深度图像预测 | ROI、HOG 特征、Ridge 回归 |
| Experiment 03 | 股票价格区间预测 | ATR、Conformal Prediction、稳定性检验 |
| Experiment 04 | 长尾图像分类 | ImageNet 预训练特征、MobileNetV2、LinearSVC |
| Experiment 05 | 变压器未来油温预测 | LightGBM、GRU 时序模型 |

### Experiment Highlights

- **Industrial Prediction:** 利用历史批次信息与生产过程变量构建特征，并针对不同预测目标选择合适的信息集合。
- **Needle Depth Estimation:** 比较几何特征与 HOG 图像特征，探索小样本条件下的图像回归方法。
- **Stock Interval Prediction:** 研究价格区间构建及覆盖率与区间宽度之间的权衡，并开展多随机种子稳定性检验。
- **Long-Tailed Classification:** 利用预训练视觉模型提取图像特征，结合类别加权分类器改善长尾数据分类表现。
- **Oil Temperature Forecasting:** 根据未来运行计划预测96小时油温变化，对比传统机器学习与循环神经网络。

## 2. Repository Structure

```text
Big-Data-and-Artificial-Intelligence/
│
├── README.md
│
├── requirements/
│
├── Experiment_01_Industrial_Prediction/
│
├── Experiment_02_Needle_Depth/
│
├── Experiment_03_Stock_Prediction/
│
├── Experiment_04_Long_Tailed_Classification/
│
└── Experiment_05_Oil_Temperature/
```

各实验目录进一步包含对应的源代码、模型训练脚本、验证程序及部分实验记录。具体文件组织以各目录实际内容为准。

## 3. Methodology and Evaluation

五项实验分别采用适合任务特点的建模方法，并通过相应评价指标进行比较：

- 工业过程预测：WMAPE及综合评分。
- 针刺深度预测：MAE。
- 股票价格区间预测：MAE、MAPE、PICP及区间宽度指标。
- 长尾图像分类：Macro-F1。
- 变压器油温预测：MAE及分时段预测误差。

实验过程中保留了部分基线方案、候选模型及未采用方案，以记录模型选择与参数调整的过程。

具体实验设置、评价结果及分析见课程实验报告。

## 4. Reproducibility

本项目使用 Python 及相关机器学习、深度学习工具完成。

不同实验的运行环境和依赖库存在差异，具体依赖以各实验目录提供的配置文件及源码为准。

需要注意：

- 部分脚本依赖原始课程数据集，请根据代码中的数据路径配置本地文件。
- 原始课程数据集未随仓库公开。
- 不同实验的训练、验证及预测流程有所区别，并非所有脚本均支持开箱即用。
- 随机种子及实验参数以各实验源码和对应记录为准。

## 5. Notes and Limitations

本仓库主要用于课程学习、实验记录及代码展示。

为遵守课程数据使用要求并避免公开不必要的文件，仓库不包含原始课程数据集、私人预测文件、模型权重、教师教学材料及本地审计文件。

报告中展示的交叉验证和内部留出结果属于相应实验的内部评价结果，不应直接等同于教师隐藏测试集成绩或官方最终评分。

部分实验受到样本规模、数据划分、运行环境及验证条件的限制，具体局限已在课程实验报告中说明。

---

**Project:** Big Data and Artificial Intelligence  
**Course:** 大数据与人工智能  
**Repository:** [GitHub](https://github.com/Lorain1/Big-Data-and-Artificial-Intelligence)
