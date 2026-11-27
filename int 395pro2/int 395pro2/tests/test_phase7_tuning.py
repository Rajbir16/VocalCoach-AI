"""
Phase 7 Unit Tests
Verifies hyperparameter optimization pipelines, tuned model performance, and artifacts.
"""

import os
import json
import joblib
import pytest
import pandas as pd
import numpy as np
from src.models.train_models import FEATURE_COLS
import config

TUNED_REG_PATH = config.MODELS_DIR / "tuned_best_regressor.joblib"
TUNED_CLS_PATH = config.MODELS_DIR / "tuned_best_classifier.joblib"
TUNING_SUMMARY = config.REPORTS_DIR / "phase7_tuning_summary.json"
TUNING_FIGURE = config.REPORTS_DIR / "figures" / "07_hyperparameter_tuning_comparison.png"
VAL_CSV = config.PROCESSED_DATA_DIR / "val.csv"

def test_tuning_artifacts_exist():
    assert os.path.exists(TUNED_REG_PATH), f"Tuned regressor missing at {TUNED_REG_PATH}"
    assert os.path.exists(TUNED_CLS_PATH), f"Tuned classifier missing at {TUNED_CLS_PATH}"
    assert os.path.exists(TUNING_SUMMARY), f"Tuning summary missing at {TUNING_SUMMARY}"
    assert os.path.exists(TUNING_FIGURE), f"Tuning figure missing at {TUNING_FIGURE}"
    assert TUNING_FIGURE.stat().st_size > 20000, "Figure file suspiciously small"

def test_tuned_regressor_performance():
    reg = joblib.load(TUNED_REG_PATH)
    val_df = pd.read_csv(VAL_CSV)
    X_val = val_df[FEATURE_COLS]
    y_val = val_df["final_score"].values
    
    preds = reg.predict(X_val)
    mae = float(np.mean(np.abs(y_val - preds)))
    r2 = float(1.0 - (np.sum((y_val - preds)**2) / np.sum((y_val - np.mean(y_val))**2)))
    
    assert mae < 0.08, f"Expected MAE < 0.08, got {mae:.4f}"
    assert r2 > 0.95, f"Expected R2 > 0.95, got {r2:.4f}"

def test_tuned_classifier_performance():
    cls_model = joblib.load(TUNED_CLS_PATH)
    val_df = pd.read_csv(VAL_CSV)
    X_val = val_df[FEATURE_COLS]
    y_val = val_df["fluency"].values
    
    preds = cls_model.predict(X_val)
    acc = float(np.mean(preds == y_val))
    
    assert acc > 0.95, f"Expected Accuracy > 0.95, got {acc:.4f}"

def test_tuning_summary_structure():
    with open(TUNING_SUMMARY, "r") as f:
        meta = json.load(f)
    assert "regression_tuning" in meta
    assert "classification_tuning" in meta
    assert "best_params" in meta["regression_tuning"]
    assert "best_params" in meta["classification_tuning"]
