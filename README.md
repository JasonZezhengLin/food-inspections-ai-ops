# Smarter Food Safety Inspections in Boston

**AI for Operations — Final Project (Group 22).**

Predictive analytics and risk-based resource allocation for Boston restaurant food-safety
inspections. The project predicts which establishments are most likely to have a serious
violation at their next inspection, then uses those predictions to prioritize limited
inspection capacity.

## Contents

| Path | Description |
|---|---|
| `proposal/` | Project proposal (PDF). |
| `Food_Inspections_Part1-2.ipynb` | Part 1 (data + feature engineering) and Part 2 (predictive modeling). |
| `data/model_table.csv` | Clean establishment–inspection table (train/valid/test split). |
| `data/test_predictions_original.csv` | Original Part 2 test predictions (baseline + LightGBM only). |
| `task3/` | Task 3 predictive modeling: logistic regression + LightGBM, evaluation, SHAP, and the final probability table. |

## Key deliverable

`task3/outputs/test_predictions.csv` — one row per test-period (2025–26) inspection Boston
actually carried out, with per-establishment probabilities (`p_baseline`, `p_logistic`,
`p_lightgbm`) and the observed outcome (`actual_serious`). This table is the input to the
prediction-informed scheduling policy in the operations part.

## Models (test 2025–26, scored once)

| Model | ROC-AUC | PR-AUC | Brier | Precision@100 / month |
|---|---|---|---|---|
| Historical-risk baseline | 0.680 | 0.354 | 0.160 | 0.394 |
| Logistic regression | 0.696 | 0.366 | 0.154 | 0.418 |
| **LightGBM** | **0.706** | **0.385** | **0.152** | **0.428** |

## Data

City of Boston, [Food Establishment Inspections](https://data.boston.gov/dataset/food-establishment-inspections).
