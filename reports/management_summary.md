# ECOIN AI Model Lab — Evaluation & Management Summary

## 1. Dataset & Split Integrity

- **Model Version:** v_20261211_130641
- **Source Dataset:** data\processed\cases_local.csv
- **Total Positive Final-Invoice Cases:** 96
- **Train / Test Split (Patient/Case Level):** 58 train / 21 test
- **Best Estimation Model (Lowest MAE):** xgboost_regressor

## 2. Bill Estimation Results (Final Invoice — Held-out Test Set)

| Model | N | MAE (INR) | RMSE (INR) | MAPE (%) | MdAPE (%) | <=10% | <=20% | Mean Bias (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_train_median | 21 | 60350.95 | 65291.22 | 74.98 | 50.51 | 0.0% | 0.0% | 3656.76 |
| baseline_historical_retrieval | 21 | 50447.76 | 68599.48 | 63.34 | 33.92 | 19.05% | 33.33% | 23419.1 |
| ridge_regression | 21 | 34697.28 | 39887.96 | 43.83 | 22.66 | 9.52% | 33.33% | 2806.43 |
| random_forest | 21 | 26883.56 | 33767.97 | 36.06 | 27.14 | 33.33% | 42.86% | 7715.55 |
| xgboost_regressor | 21 | 20874.89 | 27443.33 | 27.05 | 14.14 | 38.1% | 61.9% | 10359.08 |
| hybrid_tariff_xgb_retrieval | 21 | 29328.03 | 37647.86 | 38.54 | 24.58 | 23.81% | 38.1% | 14930.08 |

## 3. Package vs Open Bill Classification Results

- Verified `package_billing` vs `open_billing` labels are not yet present in the dataset.

## 4. Key Error Patterns & Recommendations

- Overestimated 14/21 cases; underestimated 7/21 cases.
- Highest MAE by room category: {'multi_sharing': {'count': 1, 'mean': 65447.02}, 'deluxe_ac': {'count': 17, 'mean': 19136.12}}
- MAE with >=2 missing fields: INR 21,962 vs <2 missing fields: INR 19,108
- **Recommendation:** Import complete hospital PPN/grade master (including GIPSA/Star PDFs) to raise deterministic coverage.
- **Recommendation:** Capture verified package vs open-billing labels and separate preauth vs final invoice amounts in live exports.
