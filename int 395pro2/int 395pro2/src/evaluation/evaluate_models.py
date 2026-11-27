"""
Final Model Evaluation & Error Analysis (Phase 8)
INT395 University Project

Evaluates tuned models on the held-out test set (NEVER used during training/tuning),
computes full metrics, generates confusion matrix, and runs error analysis.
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
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from src.models.train_models import FEATURE_COLS
import config


def evaluate_on_test_set():
    """Evaluate tuned models on the held-out test set."""
    print("=== FINAL MODEL EVALUATION ON TEST SET (PHASE 8) ===")

    # 1. Load test data
    test_path = config.PROCESSED_DATA_DIR / "test.csv"
    test_df = pd.read_csv(test_path)

    X_test = test_df[FEATURE_COLS]
    y_test_reg = test_df["final_score"].values
    y_test_cls = test_df["fluency"].values

    print(f"Test Set: {X_test.shape[0]} samples, {X_test.shape[1]} features.")
    print(f"Unique speakers in test: {test_df['speaker_id'].nunique()}")

    # 2. Load tuned models
    reg_model = joblib.load(config.MODELS_DIR / "tuned_best_regressor.joblib")
    cls_model = joblib.load(config.MODELS_DIR / "tuned_best_classifier.joblib")

    # ------- REGRESSION EVALUATION -------
    print("\n--- Regression Evaluation (Target: final_score) ---")
    y_pred_reg = reg_model.predict(X_test)

    reg_mae = float(mean_absolute_error(y_test_reg, y_pred_reg))
    reg_rmse = float(np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)))
    reg_r2 = float(r2_score(y_test_reg, y_pred_reg))

    print(f"  MAE:  {reg_mae:.4f}")
    print(f"  RMSE: {reg_rmse:.4f}")
    print(f"  R²:   {reg_r2:.4f}")

    reg_metrics = {
        "MAE": round(reg_mae, 4),
        "RMSE": round(reg_rmse, 4),
        "R2": round(reg_r2, 4)
    }

    # ------- CLASSIFICATION EVALUATION -------
    print("\n--- Classification Evaluation (Target: fluency) ---")
    y_pred_cls = cls_model.predict(X_test)

    cls_acc = float(accuracy_score(y_test_cls, y_pred_cls))
    cls_prec = float(precision_score(y_test_cls, y_pred_cls, average="macro", zero_division=0))
    cls_rec = float(recall_score(y_test_cls, y_pred_cls, average="macro", zero_division=0))
    cls_macro_f1 = float(f1_score(y_test_cls, y_pred_cls, average="macro", zero_division=0))
    cls_weighted_f1 = float(f1_score(y_test_cls, y_pred_cls, average="weighted", zero_division=0))

    cls_report_dict = classification_report(y_test_cls, y_pred_cls, output_dict=True, zero_division=0)
    cls_report_text = classification_report(y_test_cls, y_pred_cls, zero_division=0)

    print(f"  Accuracy:    {cls_acc:.4f}")
    print(f"  Precision:   {cls_prec:.4f}")
    print(f"  Recall:      {cls_rec:.4f}")
    print(f"  Macro-F1:    {cls_macro_f1:.4f}")
    print(f"  Weighted-F1: {cls_weighted_f1:.4f}")
    print(f"\nClassification Report:\n{cls_report_text}")

    cls_metrics = {
        "Accuracy": round(cls_acc, 4),
        "Precision_macro": round(cls_prec, 4),
        "Recall_macro": round(cls_rec, 4),
        "Macro_F1": round(cls_macro_f1, 4),
        "Weighted_F1": round(cls_weighted_f1, 4),
        "classification_report": cls_report_dict
    }

    # ------- CONFUSION MATRIX -------
    fig_dir = config.REPORTS_DIR / "figures"
    os.makedirs(fig_dir, exist_ok=True)

    cm = confusion_matrix(y_test_cls, y_pred_cls)
    labels = sorted(list(set(y_test_cls) | set(y_pred_cls)))

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted Fluency")
    ax.set_ylabel("True Fluency")
    ax.set_title("Confusion Matrix — Gradient Boosting (Tuned) on Test Set")
    plt.tight_layout()
    cm_path = fig_dir / "08_confusion_matrix_test.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"\nSaved confusion matrix: {cm_path}")

    # ------- REGRESSION RESIDUALS PLOT -------
    residuals = y_test_reg - y_pred_reg

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Predicted vs Actual
    axes[0].scatter(y_test_reg, y_pred_reg, alpha=0.3, edgecolors="k", linewidth=0.3, s=20)
    min_val = min(y_test_reg.min(), y_pred_reg.min())
    max_val = max(y_test_reg.max(), y_pred_reg.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect Prediction")
    axes[0].set_xlabel("Actual final_score")
    axes[0].set_ylabel("Predicted final_score")
    axes[0].set_title("Predicted vs Actual (Test Set)")
    axes[0].legend()

    # Residual distribution
    axes[1].hist(residuals, bins=40, edgecolor="black", alpha=0.7, color="steelblue")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Residual (Actual − Predicted)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Residual Distribution (Mean={np.mean(residuals):.4f})")

    plt.tight_layout()
    resid_path = fig_dir / "08_regression_residuals_test.png"
    plt.savefig(resid_path, dpi=300)
    plt.close()
    print(f"Saved residual plot: {resid_path}")

    # ------- ERROR ANALYSIS -------
    print("\n--- Error Analysis ---")
    test_df["predicted_score"] = y_pred_reg
    test_df["abs_error"] = np.abs(residuals)

    # Top 10 worst predictions
    worst = test_df.nlargest(10, "abs_error")[
        ["speaker_id", "final_score", "predicted_score", "abs_error",
         "noise_level", "energy", "clarity_index", "duration_sec"]
    ]
    print("Top 10 worst regression predictions:")
    print(worst.to_string(index=False))

    # Error by noise_level bins
    test_df["noise_bin"] = pd.cut(test_df["noise_level"], bins=5)
    error_by_noise = test_df.groupby("noise_bin", observed=True)["abs_error"].agg(["mean", "count"])
    print("\nMAE by noise_level bin:")
    print(error_by_noise.to_string())

    error_analysis = {
        "top_10_worst": worst[["speaker_id", "final_score", "predicted_score", "abs_error"]].to_dict(orient="records"),
        "mean_abs_error": round(float(np.mean(np.abs(residuals))), 4),
        "std_abs_error": round(float(np.std(np.abs(residuals))), 4),
        "max_abs_error": round(float(np.max(np.abs(residuals))), 4),
        "error_by_noise_bin": {str(k): round(float(v), 4) for k, v in error_by_noise["mean"].items()}
    }

    # ------- SAVE FULL REPORT -------
    evaluation_report = {
        "phase": "Phase 8 — Final Test Set Evaluation",
        "test_set_size": int(X_test.shape[0]),
        "test_set_speakers": int(test_df["speaker_id"].nunique()),
        "regression": reg_metrics,
        "classification": cls_metrics,
        "error_analysis": error_analysis
    }

    report_path = config.REPORTS_DIR / "phase8_evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(evaluation_report, f, indent=2, default=str)
    print(f"\nSaved evaluation report: {report_path}")

    return evaluation_report


if __name__ == "__main__":
    evaluate_on_test_set()
