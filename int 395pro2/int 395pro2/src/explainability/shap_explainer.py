"""
SHAP Explainability Module (Phase 8)
INT395 University Project

Generates SHAP-based feature importance explanations for the tuned
Random Forest regressor. Produces summary, bar, and dependence plots.
"""

import os
import sys
import json
import joblib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.train_models import FEATURE_COLS
import config


def run_shap_analysis():
    """Compute SHAP values and generate explainability plots."""
    print("=== SHAP EXPLAINABILITY ANALYSIS (PHASE 8) ===")

    import shap

    # 1. Load test data and tuned regressor
    test_df = pd.read_csv(config.PROCESSED_DATA_DIR / "test.csv")
    X_test = test_df[FEATURE_COLS]

    reg_model = joblib.load(config.MODELS_DIR / "tuned_best_regressor.joblib")

    # Extract the actual RF model from the pipeline (after scaler)
    scaler = reg_model.named_steps["scaler"]
    rf_model = reg_model.named_steps["regressor"]

    # Scale the test features (same transform as pipeline)
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=FEATURE_COLS,
        index=X_test.index
    )

    print(f"Running SHAP TreeExplainer on {X_test_scaled.shape[0]} test samples...")

    # 2. Compute SHAP values using TreeExplainer (fast for RF)
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_test_scaled)

    fig_dir = config.REPORTS_DIR / "figures"
    os.makedirs(fig_dir, exist_ok=True)

    # 3. SHAP Summary Plot (beeswarm)
    print("Generating SHAP summary plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test_scaled, feature_names=FEATURE_COLS, show=False)
    plt.tight_layout()
    summary_path = fig_dir / "08_shap_summary_plot.png"
    plt.savefig(summary_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {summary_path}")

    # 4. SHAP Bar Plot (mean |SHAP|)
    print("Generating SHAP bar plot...")
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_scaled, feature_names=FEATURE_COLS,
                      plot_type="bar", show=False)
    plt.tight_layout()
    bar_path = fig_dir / "08_shap_bar_plot.png"
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"Saved: {bar_path}")

    # 5. Feature Importance from RF (sklearn native)
    rf_importances = rf_model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "rf_importance": np.round(rf_importances, 4),
        "mean_abs_shap": np.round(np.mean(np.abs(shap_values), axis=0), 4)
    }).sort_values("mean_abs_shap", ascending=False)

    print("\nFeature Importance Ranking:")
    print(importance_df.to_string(index=False))

    # 6. SHAP Dependence Plots for top 3 features
    top_features = importance_df["feature"].head(3).tolist()
    for feat in top_features:
        print(f"Generating dependence plot for '{feat}'...")
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(feat, shap_values, X_test_scaled,
                             feature_names=FEATURE_COLS, show=False, ax=ax)
        plt.tight_layout()
        dep_path = fig_dir / f"08_shap_dependence_{feat}.png"
        plt.savefig(dep_path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"Saved: {dep_path}")

    # 7. Save importance data as JSON
    shap_report = {
        "phase": "Phase 8 — SHAP Explainability",
        "explainer_type": "TreeExplainer",
        "model": "Tuned Random Forest Regressor",
        "test_samples": int(X_test.shape[0]),
        "feature_importance_ranking": importance_df.to_dict(orient="records"),
        "top_3_features": top_features,
        "expected_value": float(explainer.expected_value) if np.isscalar(explainer.expected_value) else float(explainer.expected_value[0])
    }

    report_path = config.REPORTS_DIR / "phase8_shap_report.json"
    with open(report_path, "w") as f:
        json.dump(shap_report, f, indent=2)
    print(f"\nSaved SHAP report: {report_path}")

    return shap_report


if __name__ == "__main__":
    run_shap_analysis()
