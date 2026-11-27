"""
Phase 6 Unit Tests
Verifies trained model pipelines, serialization, and validation performance benchmarks.
"""

import os
import json
import joblib
import pytest
import pandas as pd
import numpy as np
from src.models.train_models import FEATURE_COLS
import config

REG_MODEL_PATH = config.MODELS_DIR / "best_regressor.joblib"
CLS_MODEL_PATH = config.MODELS_DIR / "best_classifier.joblib"
BUNDLE_PATH = config.MODELS_DIR / "all_models_bundle.joblib"
PERF_JSON = config.REPORTS_DIR / "phase6_model_performance.json"
VAL_CSV = config.PROCESSED_DATA_DIR / "val.csv"

def test_model_files_exist():
    assert os.path.exists(REG_MODEL_PATH), f"Best regressor missing at {REG_MODEL_PATH}"
    assert os.path.exists(CLS_MODEL_PATH), f"Best classifier missing at {CLS_MODEL_PATH}"
    assert os.path.exists(BUNDLE_PATH), f"All models bundle missing at {BUNDLE_PATH}"
    assert os.path.exists(PERF_JSON), f"Performance JSON missing at {PERF_JSON}"

def test_best_regressor_performance():
    reg = joblib.load(REG_MODEL_PATH)
    val_df = pd.read_csv(VAL_CSV)
    X_val = val_df[FEATURE_COLS]
    y_val = val_df["final_score"].values
    
    preds = reg.predict(X_val)
    mae = float(np.mean(np.abs(y_val - preds)))
    r2 = float(1.0 - (np.sum((y_val - preds)**2) / np.sum((y_val - np.mean(y_val))**2)))
    
    assert mae < 0.12, f"Expected MAE < 0.12, got {mae:.4f}"
    assert r2 > 0.90, f"Expected R2 > 0.90, got {r2:.4f}"

def test_best_classifier_performance():
    cls_model = joblib.load(CLS_MODEL_PATH)
    val_df = pd.read_csv(VAL_CSV)
    X_val = val_df[FEATURE_COLS]
    y_val = val_df["fluency"].values
    
    preds = cls_model.predict(X_val)
    acc = float(np.mean(preds == y_val))
    
    assert acc > 0.90, f"Expected Accuracy > 0.90, got {acc:.4f}"

def test_live_inference_single_sample():
    reg = joblib.load(REG_MODEL_PATH)
    cls_model = joblib.load(CLS_MODEL_PATH)
    
    # Construct a sample dictionary representing candidate audio input
    sample_dict = {
        "noise_level": 0.15,
        "energy": 0.72,
        "pitch": 215,
        "mfcc_mean": 0.56,
        "mfcc_std": 0.08,
        "duration_sec": 4.2,
        "completeness": 0.94,
        "snr_proxy": 0.72 / 0.15,
        "clarity_index": 0.72 * (1.0 - 0.15),
        "pitch_energy_ratio": 215 / (0.72 * 100),
        "mfcc_spread": 0.08 / 0.56,
        "pace_proxy": 4.2 / 0.94,
        "age": 22,
        "gender_M": 1,
        "device_mobile": 0,
        "env_home": 1,
        "env_lab": 0,
        "env_outdoor": 0
    }
    sample_df = pd.DataFrame([sample_dict])[FEATURE_COLS]
    
    pred_score = float(reg.predict(sample_df)[0])
    pred_fluency = int(cls_model.predict(sample_df)[0])
    
    assert 5.0 <= pred_score <= 9.0, f"Predicted score out of bounds: {pred_score}"
    assert pred_fluency in [4, 5, 6, 7, 8], f"Predicted fluency out of bounds: {pred_fluency}"
