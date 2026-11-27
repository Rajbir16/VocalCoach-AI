"""
Machine Learning Training Pipeline (Phase 6)
INT395 University Project

Trains multiple baseline and advanced models for proficiency regression
and fluency classification using Scikit-Learn pipelines.
Fitted exclusively on train.csv and evaluated on val.csv.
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
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, classification_report
)
import config

FEATURE_COLS = [
    "noise_level", "energy", "pitch", "mfcc_mean", "mfcc_std",
    "duration_sec", "completeness", "snr_proxy", "clarity_index",
    "pitch_energy_ratio", "mfcc_spread", "pace_proxy",
    "age", "gender_M", "device_mobile",
    "env_home", "env_lab", "env_outdoor"
]

def train_and_evaluate_models():
    print("=== STARTING MODEL DEVELOPMENT & TRAINING (PHASE 6) ===")
    
    # 1. Load Data
    train_path = config.PROCESSED_DATA_DIR / "train.csv"
    val_path = config.PROCESSED_DATA_DIR / "val.csv"
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError("Train or Val CSV not found. Run Phase 5 first.")
        
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    X_train = train_df[FEATURE_COLS]
    y_train_reg = train_df["final_score"].values
    y_train_cls = train_df["fluency"].values
    
    X_val = val_df[FEATURE_COLS]
    y_val_reg = val_df["final_score"].values
    y_val_cls = val_df["fluency"].values
    
    print(f"Training Set: {X_train.shape[0]} samples, {X_train.shape[1]} features.")
    print(f"Validation Set: {X_val.shape[0]} samples, {X_val.shape[1]} features.")
    
    models_dir = config.MODELS_DIR
    os.makedirs(models_dir, exist_ok=True)
    
    results = {
        "regression": {},
        "classification": {}
    }
    
    # -------------------------------------------------------------------------
    # PART 1: PRIMARY REGRESSION TASK (Predict final_score)
    # -------------------------------------------------------------------------
    print("\n--- Training Regression Models (Target: final_score) ---")
    
    reg_models = {
        "Dummy_Mean_Baseline": DummyRegressor(strategy="mean"),
        "Ridge_Regression": Ridge(alpha=1.0, random_state=config.RANDOM_SEED),
        "Decision_Tree": DecisionTreeRegressor(max_depth=6, random_state=config.RANDOM_SEED),
        "Support_Vector_Regressor": SVR(C=1.0, epsilon=0.05),
        "Random_Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=config.RANDOM_SEED, n_jobs=-1),
        "Gradient_Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=config.RANDOM_SEED)
    }
    
    trained_reg_pipelines = {}
    
    for name, model in reg_models.items():
        # Build pipeline with StandardScaler
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", model)
        ])
        
        pipe.fit(X_train, y_train_reg)
        y_pred = pipe.predict(X_val)
        
        mae = float(mean_absolute_error(y_val_reg, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_val_reg, y_pred)))
        r2 = float(r2_score(y_val_reg, y_pred))
        
        results["regression"][name] = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4)
        }
        trained_reg_pipelines[name] = pipe
        print(f"  {name:25s} -> MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
        
    # -------------------------------------------------------------------------
    # PART 2: SECONDARY CLASSIFICATION TASK (Predict fluency)
    # -------------------------------------------------------------------------
    print("\n--- Training Classification Models (Target: fluency) ---")
    
    cls_models = {
        "Dummy_Majority_Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED),
        "Decision_Tree_Classifier": DecisionTreeClassifier(max_depth=6, random_state=config.RANDOM_SEED),
        "Random_Forest_Classifier": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=config.RANDOM_SEED, n_jobs=-1),
        "Gradient_Boosting_Classifier": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=config.RANDOM_SEED)
    }
    
    trained_cls_pipelines = {}
    
    for name, model in cls_models.items():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", model)
        ])
        
        pipe.fit(X_train, y_train_cls)
        y_pred = pipe.predict(X_val)
        
        acc = float(accuracy_score(y_val_cls, y_pred))
        macro_f1 = float(f1_score(y_val_cls, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_val_cls, y_pred, average="weighted", zero_division=0))
        
        results["classification"][name] = {
            "Accuracy": round(acc, 4),
            "Macro_F1": round(macro_f1, 4),
            "Weighted_F1": round(weighted_f1, 4)
        }
        trained_cls_pipelines[name] = pipe
        print(f"  {name:28s} -> Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}")
        
    # -------------------------------------------------------------------------
    # Save Best Models and Pipelines
    # -------------------------------------------------------------------------
    # Best Regressor by lowest validation MAE
    best_reg_name = min(results["regression"], key=lambda k: results["regression"][k]["MAE"])
    best_reg_pipe = trained_reg_pipelines[best_reg_name]
    best_reg_path = models_dir / "best_regressor.joblib"
    joblib.dump(best_reg_pipe, best_reg_path)
    
    # Best Classifier by highest validation Macro F1
    best_cls_name = max(results["classification"], key=lambda k: results["classification"][k]["Macro_F1"])
    best_cls_pipe = trained_cls_pipelines[best_cls_name]
    best_cls_path = models_dir / "best_classifier.joblib"
    joblib.dump(best_cls_pipe, best_cls_path)
    
    # Save all models dictionary
    all_models_bundle = {
        "regression_models": trained_reg_pipelines,
        "classification_models": trained_cls_pipelines,
        "feature_cols": FEATURE_COLS
    }
    bundle_path = models_dir / "all_models_bundle.joblib"
    joblib.dump(all_models_bundle, bundle_path)
    
    print(f"\nBest Regressor:  {best_reg_name} (saved to {best_reg_path})")
    print(f"Best Classifier: {best_cls_name} (saved to {best_cls_path})")
    
    # Save Results Summary JSON
    summary_path = config.REPORTS_DIR / "phase6_model_performance.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved model training summary to: {summary_path}")
    
    return results

if __name__ == "__main__":
    train_and_evaluate_models()
