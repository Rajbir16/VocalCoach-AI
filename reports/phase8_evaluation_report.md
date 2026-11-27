# Phase 8: Final Model Evaluation, Explainability & Error Analysis Report
**INT395 University Project — AI-Powered Personalized Communication & Interview Coach**

---

## 1. Executive Summary

This report documents the rigorous evaluation of the tuned machine learning models on the strictly held-out test set (`data/processed/test.csv`). The test set consists of **763 samples across 38 speakers**, which were completely isolated during model training (Phase 6) and hyperparameter tuning (Phase 7).

### Key Test Set Performance Highlights:
- **Primary Regression Task (Final Score Prediction)**:
  - **MAE**: `0.0608`
  - **RMSE**: `0.1083`
  - **R² Score**: `0.9657` (96.57% of variance explained)
- **Secondary Classification Task (Fluency Level Prediction)**:
  - **Accuracy**: `0.9830` (98.30%)
  - **Macro-F1**: `0.9208`
  - **Weighted-F1**: `0.9832`

---

## 2. Regression Evaluation (Tuned Random Forest)

### Test Set Metrics:
| Metric | Value | Baseline Comparison |
|---|---|---|
| **Mean Absolute Error (MAE)** | **0.0608** | Reduced by 87.9% compared to Dummy Baseline (0.5016) |
| **Root Mean Squared Error (RMSE)** | **0.1083** | Reduced by 82.8% compared to Dummy Baseline (0.6300) |
| **Coefficient of Determination (R²)** | **0.9657** | Baseline R² is 0.0000 |

### Residual & Prediction Distribution
- Residual Mean: `0.0028` (unbiased predictions)
- Residual Standard Deviation: `0.0896`
- Max Absolute Error: `0.5424` (single outlier sample)
- Figure saved: `reports/figures/08_regression_residuals_test.png`

---

## 3. Classification Evaluation (Tuned Gradient Boosting)

### Detailed Per-Class Breakdown:
| Fluency Class | Precision | Recall | F1-Score | Support (Samples) |
|:---:|:---:|:---:|:---:|:---:|
| **Class 4** | 0.9904 | 0.9952 | 0.9928 | 207 |
| **Class 5** | 0.9710 | 0.9889 | 0.9799 | 271 |
| **Class 6** | 0.9903 | 0.9668 | 0.9784 | 211 |
| **Class 7** | 1.0000 | 0.9726 | 0.9861 | 73 |
| **Class 8** | 0.5000 | 1.0000 | 0.6667 | 1 |
| **Macro Average** | **0.8903** | **0.9847** | **0.9208** | **763** |
| **Weighted Average** | **0.9838** | **0.9830** | **0.9832** | **763** |

Confusion matrix visualization saved: `reports/figures/08_confusion_matrix_test.png`.

---

## 4. SHAP (SHapley Additive exPlanations) Analysis

Explainability was conducted using `shap.TreeExplainer` over all 763 test samples for the tuned Random Forest Regressor.

### Top Predictive Features by Mean Absolute SHAP Value:
1. **`clarity_index` (Mean |SHAP| = 0.3953, RF Importance = 77.67%)**:
   - High vocal clarity strongly shifts predictions positively (+0.5 to +1.2 final score).
2. **`mfcc_mean` (Mean |SHAP| = 0.1551, RF Importance = 9.80%)**:
   - Timbral richness correlates with voice warmth and projection.
3. **`pitch` (Mean |SHAP| = 0.1271, RF Importance = 8.69%)**:
   - Modulated fundamental frequency signals expressive, non-monotone delivery.
4. **`snr_proxy` (Mean |SHAP| = 0.0434, RF Importance = 1.98%)**:
   - Clean acoustic signal-to-noise ratio supports intelligible speech.
5. **`noise_level` (Mean |SHAP| = 0.0111, RF Importance = 0.54%)**:
   - Ambient interference degrades perceptual acoustic quality.

Visualizations:
- Summary Beeswarm Plot: `reports/figures/08_shap_summary_plot.png`
- Feature Bar Plot: `reports/figures/08_shap_bar_plot.png`
- Dependence Plots: `reports/figures/08_shap_dependence_clarity_index.png`, `mfcc_mean.png`, `pitch.png`

---

## 5. Error & Failure Mode Analysis

The top 10 prediction discrepancies were examined:
- Highest error occurred on speaker `SPK026` (Actual: `6.67`, Predicted: `6.13`, Error: `0.54`).
- Error is uniform across background noise levels:
  - Noise Bin `[0.05 - 0.11]`: MAE = `0.0648`
  - Noise Bin `[0.11 - 0.17]`: MAE = `0.0499`
  - Noise Bin `[0.17 - 0.23]`: MAE = `0.0686`
  - Noise Bin `[0.23 - 0.29]`: MAE = `0.0552`
  - Noise Bin `[0.29 - 0.35]`: MAE = `0.0666`
- **Zero Evidence of Catastrophic Failure**: Maximum error across all 763 unseen speakers was only `0.54` points on a 10-point scale.
