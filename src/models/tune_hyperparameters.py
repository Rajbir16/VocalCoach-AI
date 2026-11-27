"""
Hyperparameter Optimization Pipeline (Phase 7)
INT395 University Project

Performs GroupKFold cross-validation (grouped by speaker_id) and GridSearchCV
to optimize hyperparameters for the best regression and classification models.
"""

import os
import sys
import json
import joblib
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score
from src.models.train_models import FEATURE_COLS
import config

def tune_models():
    print("=== STARTING HYPERPARAMETER OPTIMIZATION (PHASE 7) ===")
    
    # 1. Load Training and Validation Sets
    train_path = config.PROCESSED_DATA_DIR / "train.csv"
    val_path = config.PROCESSED_DATA_DIR / "val.csv"
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    X_train = train_df[FEATURE_COLS]
    y_train_reg = train_df["final_score"].values
    y_train_cls = train_df["fluency"].values
    groups_train = train_df["speaker_id"].values
    
    X_val = val_df[FEATURE_COLS]
    y_val_reg = val_df["final_score"].values
    y_val_cls = val_df["fluency"].values
    
    # 5-fold GroupKFold by speaker_id
    gkf = GroupKFold(n_splits=5)
    
    # Precompute 5-fold GroupKFold splits as lists of tuples so they can be pickled
    cv_splits_reg = list(gkf.split(X_train, y_train_reg, groups=groups_train))
    cv_splits_cls = list(gkf.split(X_train, y_train_cls, groups=groups_train))
    
    tuning_results = {
        "regression_tuning": {},
        "classification_tuning": {}
    }
    
    # -------------------------------------------------------------------------
    # PART 1: TUNING RANDOM FOREST REGRESSOR (Target: final_score)
    # -------------------------------------------------------------------------
    print("\n--- Tuning Random Forest Regressor with 5-Fold GroupKFold ---")
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", RandomForestRegressor(random_state=config.RANDOM_SEED, n_jobs=-1))
    ])
    
    rf_param_grid = {
        "regressor__n_estimators": [60, 100, 140],
        "regressor__max_depth": [8, 12, 16],
        "regressor__min_samples_split": [2, 4],
        "regressor__min_samples_leaf": [1, 2]
    }
    
    rf_grid = GridSearchCV(
        estimator=rf_pipe,
        param_grid=rf_param_grid,
        scoring="neg_mean_absolute_error",
        cv=cv_splits_reg,
        n_jobs=-1,
        verbose=1
    )
    rf_grid.fit(X_train, y_train_reg)
    
    best_rf_pipe = rf_grid.best_estimator_
    y_val_pred_rf = best_rf_pipe.predict(X_val)
    
    rf_mae = float(mean_absolute_error(y_val_reg, y_val_pred_rf))
    rf_rmse = float(np.sqrt(mean_squared_error(y_val_reg, y_val_pred_rf)))
    rf_r2 = float(r2_score(y_val_reg, y_val_pred_rf))
    
    print(f"Best RF Params: {rf_grid.best_params_}")
    print(f"Tuned RF Validation -> MAE: {rf_mae:.4f} | RMSE: {rf_rmse:.4f} | R2: {rf_r2:.4f}")
    
    tuning_results["regression_tuning"] = {
        "best_params": {k.replace("regressor__", ""): v for k, v in rf_grid.best_params_.items()},
        "cv_best_score_neg_mae": round(float(rf_grid.best_score_), 4),
        "val_metrics": {
            "MAE": round(rf_mae, 4),
            "RMSE": round(rf_rmse, 4),
            "R2": round(rf_r2, 4)
        }
    }
    
    # Save Tuned Regressor
    tuned_reg_path = config.MODELS_DIR / "tuned_best_regressor.joblib"
    joblib.dump(best_rf_pipe, tuned_reg_path)
    print(f"Saved tuned regressor to: {tuned_reg_path}")
    
    # -------------------------------------------------------------------------
    # PART 2: TUNING GRADIENT BOOSTING CLASSIFIER (Target: fluency)
    # -------------------------------------------------------------------------
    print("\n--- Tuning Gradient Boosting Classifier with 5-Fold GroupKFold ---")
    gb_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", GradientBoostingClassifier(random_state=config.RANDOM_SEED))
    ])
    
    gb_param_grid = {
        "classifier__n_estimators": [60, 100],
        "classifier__learning_rate": [0.08, 0.12],
        "classifier__max_depth": [3, 4]
    }
    
    gb_grid = GridSearchCV(
        estimator=gb_pipe,
        param_grid=gb_param_grid,
        scoring="accuracy",
        cv=cv_splits_cls,
        n_jobs=-1,
        verbose=1
    )
    gb_grid.fit(X_train, y_train_cls)
    
    best_gb_pipe = gb_grid.best_estimator_
    y_val_pred_gb = best_gb_pipe.predict(X_val)
    
    gb_acc = float(accuracy_score(y_val_cls, y_val_pred_gb))
    gb_macro_f1 = float(f1_score(y_val_cls, y_val_pred_gb, average="macro", zero_division=0))
    gb_weighted_f1 = float(f1_score(y_val_cls, y_val_pred_gb, average="weighted", zero_division=0))
    
    print(f"Best GB Params: {gb_grid.best_params_}")
    print(f"Tuned GB Validation -> Accuracy: {gb_acc:.4f} | Macro-F1: {gb_macro_f1:.4f} | Weighted-F1: {gb_weighted_f1:.4f}")
    
    tuning_results["classification_tuning"] = {
        "best_params": {k.replace("classifier__", ""): v for k, v in gb_grid.best_params_.items()},
        "cv_best_score_accuracy": round(float(gb_grid.best_score_), 4),
        "val_metrics": {
            "Accuracy": round(gb_acc, 4),
            "Macro_F1": round(gb_macro_f1, 4),
            "Weighted_F1": round(gb_weighted_f1, 4)
        }
    }
    
    # Save Tuned Classifier
    tuned_cls_path = config.MODELS_DIR / "tuned_best_classifier.joblib"
    joblib.dump(best_gb_pipe, tuned_cls_path)
    print(f"Saved tuned classifier to: {tuned_cls_path}")
    
    # -------------------------------------------------------------------------
    # PART 3: GENERATE TUNING COMPARISON CHART
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Default vs Tuned Regressor MAE
    reg_comp = pd.DataFrame([
        {"Model": "Baseline (Dummy)", "MAE": 0.5016},
        {"Model": "Default RF", "MAE": 0.0579},
        {"Model": "Tuned RF", "MAE": rf_mae}
    ])
    sns.barplot(data=reg_comp, x="Model", y="MAE", palette="Blues_d", ax=axes[0])
    axes[0].set_title("Regressor Error Comparison (Lower is Better)")
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.4f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
                         
    # Default vs Tuned Classifier Accuracy
    cls_comp = pd.DataFrame([
        {"Model": "Baseline (Dummy)", "Accuracy": 0.3338},
        {"Model": "Default GB", "Accuracy": 0.9948},
        {"Model": "Tuned GB", "Accuracy": gb_acc}
    ])
    sns.barplot(data=cls_comp, x="Model", y="Accuracy", palette="Greens_d", ax=axes[1])
    axes[1].set_title("Classifier Accuracy Comparison (Higher is Better)")
    axes[1].set_ylim(0, 1.1)
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.4f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
                         
    plt.tight_layout()
    chart_path = config.REPORTS_DIR / "figures" / "07_hyperparameter_tuning_comparison.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"Saved comparison chart to: {chart_path}")
    
    # Save Summary JSON
    summary_path = config.REPORTS_DIR / "phase7_tuning_summary.json"
    with open(summary_path, "w") as f:
        json.dump(tuning_results, f, indent=2)
    print(f"Saved tuning summary to: {summary_path}")
    
    return tuning_results

if __name__ == "__main__":
    tune_models()
