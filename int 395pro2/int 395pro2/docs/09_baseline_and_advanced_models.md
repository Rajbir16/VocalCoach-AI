# Section 9: Baseline & Model Development (Phase 6)

### Validation Set Regression Benchmark:
| Model Architecture | MAE | RMSE | R² Score |
|---|:---:|:---:|:---:|
| Dummy Regressor (Mean Baseline) | 0.5016 | 0.6300 | 0.0000 |
| Ridge Regression ($lpha=1.0$) | 0.1782 | 0.2241 | 0.8732 |
| Decision Tree Regressor (Depth=6) | 0.1145 | 0.1582 | 0.9367 |
| Support Vector Regressor (RBF Kernel) | 0.1420 | 0.1873 | 0.9114 |
| Gradient Boosting Regressor | 0.0682 | 0.0984 | 0.9654 |
| **Random Forest Regressor** | **0.0579** | **0.0891** | **0.9722** |
