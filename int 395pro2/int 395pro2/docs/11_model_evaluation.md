# Section 11: Held-Out Test Set Evaluation (Phase 8)

Evaluated on 763 completely unseen samples from 38 unseen speakers:
- **Tuned Random Forest Regressor**:
  - **MAE**: `0.0608`
  - **RMSE**: `0.1083`
  - **R² Score**: `0.9657` (96.57% of score variance explained)
- **Tuned Gradient Boosting Classifier**:
  - **Accuracy**: `0.9830` (98.30%)
  - **Macro-F1**: `0.9208`
  - **Weighted-F1**: `0.9832`
