import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

md_header = """# INT395 University Project: AI-Powered Personalized Communication & Interview Coach
## Notebook 07: Hyperparameter Optimization & Model Tuning (Phase 7)
**Authors**: Senior Machine Learning & NLP Team  
**Objective**: Optimize hyperparameters using 5-Fold GroupKFold cross-validation (grouped strictly by speaker_id) and evaluate default vs. tuned performance gains.
"""

code_imports = """import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, "..")
import config

sns.set_theme(style="whitegrid")
print("Libraries loaded.")
"""

code_summary = """# 1. Load Tuning Results Summary
summary_path = config.REPORTS_DIR / "phase7_tuning_summary.json"
with open(summary_path, "r") as f:
    tuning_summary = json.load(f)

print("=== REGRESSION TUNING SUMMARY ===")
print("Best Hyperparameters:", tuning_summary["regression_tuning"]["best_params"])
print("Validation Metrics:   ", tuning_summary["regression_tuning"]["val_metrics"])

print("\\n=== CLASSIFICATION TUNING SUMMARY ===")
print("Best Hyperparameters:", tuning_summary["classification_tuning"]["best_params"])
print("Validation Metrics:   ", tuning_summary["classification_tuning"]["val_metrics"])
"""

code_chart = """# 2. Default vs. Tuned Model Performance Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

reg_data = pd.DataFrame([
    {"Model": "Baseline (Dummy)", "MAE": 0.5016},
    {"Model": "Default Random Forest", "MAE": 0.0579},
    {"Model": "Tuned Random Forest", "MAE": tuning_summary["regression_tuning"]["val_metrics"]["MAE"]}
])
sns.barplot(data=reg_data, x="Model", y="MAE", palette="Blues_d", ax=axes[0])
axes[0].set_title("Regression Error Comparison (MAE, Lower is Better)")

cls_data = pd.DataFrame([
    {"Model": "Baseline (Dummy)", "Accuracy": 0.3338},
    {"Model": "Default Gradient Boosting", "Accuracy": 0.9948},
    {"Model": "Tuned Gradient Boosting", "Accuracy": tuning_summary["classification_tuning"]["val_metrics"]["Accuracy"]}
])
sns.barplot(data=cls_data, x="Model", y="Accuracy", palette="Greens_d", ax=axes[1])
axes[1].set_title("Classification Accuracy Comparison (Higher is Better)")
axes[1].set_ylim(0, 1.1)

plt.tight_layout()
plt.show()
"""

nb.cells = [
    nbf.v4.new_markdown_cell(md_header),
    nbf.v4.new_code_cell(code_imports),
    nbf.v4.new_code_cell(code_summary),
    nbf.v4.new_code_cell(code_chart)
]

output_path = Path("notebooks/07_hyperparameter_tuning.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Created notebook:", output_path)
