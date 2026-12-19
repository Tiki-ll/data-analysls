# 项目二：客户流失预测机器学习模型

> 电信客户流失二分类预测：从 EDA、特征工程到多模型对比与可解释性分析，是机器学习岗位的**标杆项目**。

## 一、业务背景与目标

电信行业获客成本高昂，客户流失（Churn）直接侵蚀营收。本项目目标是：

- 构建一个预测客户流失概率的分类模型
- 找出驱动流失的关键因素，为运营团队提供**可执行的挽留策略**

这是一个典型的**二分类 + 可解释性**问题，兼顾模型性能与业务落地。

## 二、技术栈

| 环节 | 工具 |
|------|------|
| 数据处理 | Pandas / NumPy |
| 建模 | Scikit-learn（逻辑回归 / 随机森林 / 梯度提升树） |
| 评估 | ROC-AUC / F1 / 混淆矩阵 / 5 折交叉验证 |
| 可解释性 | Permutation Importance（免额外依赖） |
| 可视化 | Matplotlib |

## 三、数据集说明

合成数据（`data/telecom_churn.csv`，6000 条客户记录，流失率约 26%）内置真实业务规律：

- 在网时长越短越易流失（新用户风险高）
- 月付合约流失率显著高于年付
- 高月费 + 无技术支持更易流失
- 老年、无亲属支持用户流失率偏高

由 `src/generate_data.py` 生成，固定种子可复现。

**特征**：性别、老年人、伴侣、家属、在网时长、合约类型、网络服务、付费方式、技术支持、Streaming、月费、总费用 + 派生的单位月费、是否新客户。

## 四、建模流程

### 1. 探索性分析（EDA）
流失占比、在网时长分布、合约类型流失率、月费分布。

### 2. 特征工程
- 类别特征 → OneHot 编码
- 数值特征 → 标准化
- 构造新特征：`charge_per_month`、`is_new_customer`
- 用 `ColumnTransformer + Pipeline` 封装，**杜绝数据泄露**

### 3. 多模型对比

| 模型 | 测试 AUC | 5折CV AUC | 特点 |
|------|---------|-----------|------|
| 逻辑回归 | **0.8585** | 0.8563 | 基线模型，可解释性强，本项目最佳 |
| 随机森林 | 0.8382 | 0.8318 | 非线性能力强，抗过拟合 |
| 梯度提升树 | 0.8520 | 0.8320 |  boosting 集成 |
| XGBoost | 0.8508 | 0.8395 | 工业界主流，正则化强、CV 最稳 |

采用 **5 折分层交叉验证** 评估 AUC，避免单次划分的偶然性。四模型并列对比，展示对不同算法族的掌握。

### 4. 可解释性（SHAP）⭐
用 **SHAP（SHapley Additive exPlanations）** 对 XGBoost 模型做博弈论级别的特征归因：
- **蜂群图（beeswarm）**：展示每个特征对预测的正/负向影响及分布
- **重要性条形图**：平均 |SHAP 值| 排序，量化特征贡献

关键发现：月费、在网时长、合约类型（月付）、光纤网络、无技术支持 是驱动流失的 Top 因素，与业务直觉一致。SHAP 失败时自动回退到 Permutation Importance，保证脚本健壮性。

## 五、项目成果

| 文件 | 说明 |
|------|------|
| `output/eda.png` | 探索性分析四宫格 |
| `output/roc_curve.png` | 四模型 ROC 曲线对比 |
| `output/confusion_matrix.png` | 最佳模型混淆矩阵 |
| `output/shap_beeswarm.png` | **SHAP 特征影响蜂群图** |
| `output/shap_importance.png` | **SHAP 特征重要性排序** |
| `output/metrics.json` | 各模型指标与 SHAP 关键特征 |

> 真实指标见 `output/metrics.json`（脚本运行后自动生成）。

## 六、如何运行

```bash
pip install pandas numpy matplotlib scikit-learn xgboost shap
python src/generate_data.py     # 生成数据
python src/train.py             # 训练并输出所有图表与指标（含 SHAP）
```


