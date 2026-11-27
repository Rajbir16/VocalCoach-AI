# Section 10: Hyperparameter Tuning via 5-Fold GroupKFold

Implemented in `src/models/tune_hyperparameters.py`:
- 5-Fold `GroupKFold` grouped by `speaker_id` to prevent cross-validation leakage.
- **Random Forest Best Parameters**:
  - `max_depth`: 16
  - `min_samples_leaf`: 1
  - `min_samples_split`: 2
  - `n_estimators`: 140
- **Gradient Boosting Best Parameters**:
  - `learning_rate`: 0.08
  - `max_depth`: 4
  - `n_estimators`: 100
