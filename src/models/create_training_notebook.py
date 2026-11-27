import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

md_header = """# INT395 University Project: AI-Powered Personalized Communication & Interview Coach
## Notebook 06: Model Training & Baseline Comparison (Phase 6)
**Authors**: Senior Machine Learning & NLP Team  
**Objective**: Train and benchmark regression models (Proficiency Score) and classification models (Fluency) against baselines using leak-free Scikit-Learn pipelines.
"""

code_imports = """import os
import sys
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

code_results = """# 1. Load Training and Validation Performance Summary
results_json = config.REPORTS_DIR / "phase6_model_performance.json"
import json
with open(results_json, "r") as f:
    perf = json.load(f)

reg_df = pd.DataFrame(perf["regression"]).T
cls_df = pd.DataFrame(perf["classification"]).T

print("=== REGRESSION PERFORMANCE (Target: final_score) ===")
display(reg_df)

print("\\n=== CLASSIFICATION PERFORMANCE (Target: fluency) ===")
display(cls_df)
"""

code_plots = """# 2. Model Comparison Visualizations
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Regression R2 comparison
reg_plot = reg_df.reset_index().rename(columns={"index": "Model"})
sns.barplot(data=reg_plot, x="R2", y="Model", palette="Blues_r", ax=axes[0])
axes[0].set_title("Validation R² Score Comparison (Higher is Better)")
axes[0].set_xlim(-0.1, 1.0)

# Classification Accuracy comparison
cls_plot = cls_df.reset_index().rename(columns={"index": "Model"})
sns.barplot(data=cls_plot, x="Accuracy", y="Model", palette="Greens_r", ax=axes[1])
axes[1].set_title("Validation Accuracy Comparison (Higher is Better)")
axes[1].set_xlim(0.0, 1.05)

plt.tight_layout()
plt.show()
"""

code_inference_test = """# 3. Best Model Inference Demonstration
best_reg = joblib.load(config.MODELS_DIR / "best_regressor.joblib")
best_cls = joblib.load(config.MODELS_DIR / "best_classifier.joblib")

val_df = pd.read_csv(config.PROCESSED_DATA_DIR / "val.csv")
from src.models.train_models import FEATURE_COLS

X_val = val_df[FEATURE_COLS]
pred_score = best_reg.predict(X_val[:5])
pred_fluency = best_cls.predict(X_val[:5])

demo_df = pd.DataFrame({
    "Actual_Score": val_df["final_score"][:5],
    "Predicted_Score": np.round(pred_score, 2),
    "Actual_Fluency": val_df["fluency"][:5],
    "Predicted_Fluency": pred_fluency
})
print("=== SAMPLE INFERENCE ON VALIDATION UTTERANCES ===")
display(demo_df)
"""

nb.cells = [
    nbf.v4.new_markdown_cell(md_header),
    nbf.v4.new_code_cell(code_imports),
    nbf.v4.new_code_cell(code_results),
    nbf.v4.new_code_cell(code_plots),
    nbf.v4.new_code_cell(code_inference_test)
]

output_path = Path("notebooks/06_model_training.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Created notebook:", output_path)
