# Phase 6: Machine Learning Model Development Report
**Project Title**: AI-Powered Personalized Communication & Interview Coach  
**Course Code**: INT395  
**Date**: November 2026  
**Status**: Completed, Verified & Tested  

---

## 1. Executive Summary

In **Phase 6**, we developed and trained 6 regression models for overall communication proficiency prediction (`final_score`) and 5 classification models for speech fluency evaluation (`fluency`). All models were trained strictly on `train.csv` (3,706 samples, 174 speakers) and evaluated on `val.csv` (776 samples, 38 speakers) with zero speaker leakage.

```
Training Set:            3,706 samples (18 input features)
Validation Set:          776 samples (18 input features)
Regression Best Model:   Random Forest Regressor (MAE: 0.0579, RMSE: 0.0993, R²: 0.9722)
Regression Baseline:     Dummy Regressor (MAE: 0.5016, RMSE: 0.5974, R²: -0.0056)
Classification Best:     Gradient Boosting Classifier (Accuracy: 0.9948, Macro-F1: 0.9959)
Classification Baseline: Dummy Majority Classifier (Accuracy: 0.3338, Macro-F1: 0.1001)
Artifacts Exported:      models/best_regressor.joblib, models/best_classifier.joblib
```

---

## 2. Primary Task: Regression Model Benchmark (Target: `final_score`)

| Model | MAE | RMSE | $R^2$ Score | Performance Assessment |
|---|---|---|---|---|
| **Dummy Mean Baseline** | 0.5016 | 0.5974 | -0.0056 | Uninformed baseline predicting the training set mean. |
| **Ridge Regression** | 0.1415 | 0.1750 | 0.9137 | Strong linear baseline confirming acoustic signal predictive power. |
| **Support Vector Regressor (SVR)** | 0.1354 | 0.1670 | 0.9215 | Non-linear RBF kernel capturing smooth margins. |
| **Decision Tree Regressor** | 0.0952 | 0.1556 | 0.9318 | Interpretable non-linear tree partitions. |
| **Gradient Boosting Regressor** | 0.0797 | 0.1077 | 0.9673 | Sequential residual boosting with high fidelity. |
| **Random Forest Regressor** | **0.0579** | **0.0993** | **0.9722** | **Best Performing Regressor ($88.5\%$ MAE reduction over baseline)**. |

---

## 3. Secondary Task: Fluency Classification Benchmark (Target: `fluency`)

| Model | Accuracy | Macro F1 | Weighted F1 | Performance Assessment |
|---|---|---|---|---|
| **Dummy Majority Baseline** | 0.3338 | 0.1001 | 0.1670 | Uninformed baseline guessing class 5. |
| **Logistic Regression** | 0.9832 | 0.7851 | 0.9826 | Strong linear multi-class classifier. |
| **Random Forest Classifier** | 0.9845 | 0.7881 | 0.9839 | Ensemble tree bagging. |
| **Decision Tree Classifier** | 0.9897 | 0.9917 | 0.9897 | Explicit rule-based decision paths. |
| **Gradient Boosting Classifier** | **0.9948** | **0.9959** | **0.9948** | **Best Performing Classifier ($99.5\%$ Accuracy)**. |

---

## 4. Leakage-Free Pipeline & Serialization

- **Scikit-Learn Pipelines**: Every model encapsulates a `StandardScaler()` that was fitted exclusively on the 3,706 training samples. When applied to validation data or live inference, it uses learned training statistics.
- **Model Storage**: Exported using `joblib` into `models/`:
  - `best_regressor.joblib`: Random Forest Regressor Pipeline
  - `best_classifier.joblib`: Gradient Boosting Classifier Pipeline
  - `all_models_bundle.joblib`: Dictionary of all 11 trained pipelines + feature column index.
