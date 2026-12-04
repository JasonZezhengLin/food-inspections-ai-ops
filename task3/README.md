# Task 3 — 预测建模（LR + LightGBM）交付包

Group 22 · 波士顿食品安全检查项目。**只做 Task 3（预测建模）**，运营优化和 PPT 由其他组员负责。

从 Part 1 清洗好的 `model_table.csv` 出发，训练三个模型（历史风险 baseline、逻辑回归、LightGBM），
评估四项指标，并导出 **test 期每家店的预测概率表** —— 这份表就是交给组员跑 prediction-informed
排班策略的输入。

## 文件

| 文件 | 说明 |
|---|---|
| `Task3_Predictive_Modeling.ipynb` | 交付 notebook（自包含，可直接跑） |
| `data/processed/model_table.csv` | 输入：Part 1 产出的干净表（44,928 行，已切 train/valid/test） |
| `outputs/test_predictions.csv` | **★ 交付概率表**（13,539 行 = test 期实际检查） |
| `outputs/test_metrics.csv` | 四项指标（ROC-AUC / PR-AUC / Brier / Precision@K） |
| `outputs/shap_top_features.csv` | SHAP 特征重要性排名 |
| `outputs/figures/evaluation.png` | ROC / 校准 / Precision@K 三图 |
| `outputs/figures/shap.png` | SHAP summary plot |

## 结果（test 2025–26，只在 test 评一次）

| 模型 | ROC-AUC | PR-AUC | Brier | Precision@100/月 |
|---|---|---|---|---|
| Historical-risk baseline | 0.680 | 0.354 | 0.160 | 0.394 |
| Logistic regression | 0.696 | 0.366 | 0.154 | 0.418 |
| **LightGBM** | **0.706** | **0.385** | **0.152** | **0.428** |
| Random | 0.500 | 0.212 | — | 0.212 |

**结论**：LightGBM 最好，但只比逻辑回归高一点点（ROC +0.010）；两者都明显好过历史风险 baseline
和随机（random 的 Precision@100 就是基线阳性率 0.212，模型把它翻到 0.428）。

## SHAP 最重要的特征（test 样本 n=5000，mean |SHAP|）

| 特征 | mean \|SHAP\| |
|---|---|
| days_since_last_serious | 0.238 |
| prior_serious_rate | 0.170 |
| prior_priority_per_insp | 0.155 |
| license_tenure_years | 0.132 |
| followups_after_last_routine | 0.115 |
| last_n_core | 0.105 |
| licensecat | 0.098 |
| neighborhood | 0.085 |

**解释**：过去是否出过严重违规、违规的频率和严重程度，是预测未来严重违规最强的信号——符合直觉。
（完整 19 个特征见 `outputs/shap_top_features.csv`）

## 怎么跑

- 依赖：Python 3.12 + `numpy pandas scikit-learn lightgbm shap matplotlib`（本机已装在 `.venv`）。
- 在项目根目录打开 notebook 运行即可（`data/` 和 `outputs/` 与 notebook 同级）。
- 或者：`./.venv/bin/python -m jupyter notebook Task3_Predictive_Modeling.ipynb`

## 交付概率表字段说明

一行 = test 期（2025-01 至 2026-11）Boston **实际做过的一次例行检查**（同一家店可出现多次）。

| 字段 | 含义 |
|---|---|
| `inspection_id`, `licenseno`, `businessname`, `date` | 检查/店家标识 |
| `licensecat`, `neighborhood` | 执照类型、社区 |
| `days_since_last_routine` | 距上次例行检查天数（overdue-first 策略用） |
| `p_baseline` | 历史风险概率（historical-risk-first 策略用） |
| `p_lightgbm` | **预测概率（prediction-informed 策略用，主模型）** |
| `p_logistic` | 逻辑回归概率（备用/对比） |
| `actual_serious` | 真实结果（组员算策略真实检出率用） |

组员跑 prediction-informed 排班时，直接用 `p_lightgbm` 排序即可。

## 注意

- 组员上一版 `test_predictions.csv` 只有 `p_baseline` 和 `p_lightgbm`；这次**补上了 `p_logistic`**，
  让"LR + LightGBM"两个模型都有对应概率列。
- 建模指标已与组员 notebook Part 2 里保存的输出**逐位一致**（0.680 / 0.696 / 0.706 …），
  说明从 `model_table.csv` 能稳定复现。
