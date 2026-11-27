"""
Generates notebooks/08_model_evaluation.ipynb
INT395 University Project
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import nbformat as nbf
import config

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    cells = [
        nbf.v4.new_markdown_cell("""# Phase 8: Final Model Evaluation, Explainability & Error Analysis
**INT395 University Project: AI-Powered Personalized Communication & Interview Coach**

This notebook evaluates the tuned models on the strictly held-out `test.csv` dataset (763 samples, 38 speakers) and performs SHAP explainability analysis.
"""),
        nbf.v4.new_code_cell("""import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap

import config
from src.models.train_models import FEATURE_COLS
"""),
        nbf.v4.new_markdown_cell("""## 1. Load Held-Out Test Set and Tuned Models"""),
        nbf.v4.new_code_cell("""test_df = pd.read_csv(config.PROCESSED_DATA_DIR / "test.csv")
print(f"Test Set Shape: {test_df.shape}")
print(f"Unique Speakers in Test: {test_df['speaker_id'].nunique()}")

X_test = test_df[FEATURE_COLS]
y_test_reg = test_df["final_score"].values
y_test_cls = test_df["fluency"].values

reg_model = joblib.load(config.MODELS_DIR / "tuned_best_regressor.joblib")
cls_model = joblib.load(config.MODELS_DIR / "tuned_best_classifier.joblib")
print("Tuned models loaded successfully.")
"""),
        nbf.v4.new_markdown_cell("""## 2. Test Set Evaluation Metrics"""),
        nbf.v4.new_code_cell("""with open(config.REPORTS_DIR / "phase8_evaluation_report.json") as f:
    eval_report = json.load(f)

print("Regression Metrics (Test Set):")
print(json.dumps(eval_report["regression"], indent=2))

print("\\nClassification Metrics (Test Set):")
for k, v in eval_report["classification"].items():
    if k != "classification_report":
        print(f"  {k}: {v}")
"""),
        nbf.v4.new_markdown_cell("""## 3. SHAP Summary & Feature Importance"""),
        nbf.v4.new_code_cell("""with open(config.REPORTS_DIR / "phase8_shap_report.json") as f:
    shap_report = json.load(f)

print("Top 5 Features by Mean |SHAP| Value:")
for row in shap_report["feature_importance_ranking"][:5]:
    print(f"  - {row['feature']:20s}: Mean |SHAP|={row['mean_abs_shap']:.4f}, RF Imp={row['rf_importance']:.4f}")
"""),
        nbf.v4.new_markdown_cell("""## 4. Visualizations"""),
        nbf.v4.new_code_cell("""fig_dir = config.REPORTS_DIR / "figures"
from IPython.display import Image, display

print("Confusion Matrix on Test Set:")
display(Image(filename=str(fig_dir / "08_confusion_matrix_test.png")))

print("SHAP Summary Beeswarm Plot:")
display(Image(filename=str(fig_dir / "08_shap_summary_plot.png")))
""")
    ]
    
    nb["cells"] = cells
    out_path = config.BASE_DIR / "notebooks" / "08_model_evaluation.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created notebook: {out_path}")

if __name__ == "__main__":
    create_notebook()
