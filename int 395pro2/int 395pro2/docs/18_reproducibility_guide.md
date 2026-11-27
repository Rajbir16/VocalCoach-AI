# Section 18: Complete Reproducibility Guide

To reproduce all results from scratch:
```bash
# 1. Inspect Dataset
python src/data/inspect_dataset.py

# 2. Prepare Master Dataset
python src/data/prepare_master_dataset.py

# 3. Run EDA & Visualizations
python src/data/run_eda.py

# 4. Extract Engineered Features
python src/features/build_features.py

# 5. Split Dataset (Speaker-Grouped)
python src/data/split_data.py

# 6. Train Baseline & Advanced Models
python src/models/train_models.py

# 7. Tune Hyperparameters
python src/models/tune_hyperparameters.py

# 8. Evaluate on Held-Out Test Set & Run SHAP
python src/evaluation/evaluate_models.py
python src/explainability/shap_explainer.py

# 9. Run Test Suite
pytest tests/ -v

# 10. Launch Streamlit Application
streamlit run app/app.py
```
