"""
Feature Extraction and Matrix Construction Script (Phase 4)
INT395 University Project

Processes master dataset to construct the final machine learning feature matrix.
"""

import os
import sys
import json
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import numpy as np
from src.features.feature_pipeline import AcousticFeatureEngineer
import config

def build_features():
    print("=== STARTING FEATURE ENGINEERING (PHASE 4) ===")
    
    master_csv = config.PROCESSED_DATA_DIR / "master_spoken_english.csv"
    if not os.path.exists(master_csv):
        raise FileNotFoundError(f"Master dataset not found at {master_csv}")
        
    df = pd.read_csv(master_csv)
    print(f"Loaded master dataset: {len(df)} records.")
    
    # 1. Apply Acoustic Feature Engineering
    engineer = AcousticFeatureEngineer()
    eng_df = engineer.transform(df)
    print(f"Constructed {len(eng_df.columns)} engineered acoustic indicators:")
    for col in eng_df.columns:
        print(f"  • {col} (Mean: {eng_df[col].mean():.3f}, Std: {eng_df[col].std():.3f})")
        
    # 2. Categorical Encoding (Binary and Dummies)
    gender_binary = (df["gender"] == "M").astype(int)
    device_mobile = (df["device_type"] == "mobile").astype(int)
    env_dummies = pd.get_dummies(df["environment"], prefix="env", drop_first=True, dtype=int)
    
    # 3. Assemble Feature DataFrame
    feat_df = pd.DataFrame()
    
    # Identifiers
    feat_df["response_id"] = df["response_id"]
    feat_df["speaker_id"] = df["speaker_id"]
    
    # Demographic & Context
    feat_df["age"] = df["age"]
    feat_df["gender_M"] = gender_binary
    feat_df["device_mobile"] = device_mobile
    for col in env_dummies.columns:
        feat_df[col] = env_dummies[col]
        
    # Raw Acoustic Measurements
    feat_df["duration_sec"] = df["duration_sec"]
    feat_df["noise_level"] = df["noise_level"]
    feat_df["energy"] = df["energy"]
    feat_df["pitch"] = df["pitch"]
    feat_df["mfcc_mean"] = df["mfcc_mean"]
    feat_df["mfcc_std"] = df["mfcc_std"]
    feat_df["completeness"] = df["completeness"]
    
    # Engineered Acoustic Indicators
    for col in eng_df.columns:
        feat_df[col] = eng_df[col]
        
    # Target Labels (strictly separated for training/evaluation)
    feat_df["final_score"] = df["final_score"]
    feat_df["accuracy"] = df["accuracy"]
    feat_df["fluency"] = df["fluency"]
    feat_df["prosodic"] = df["prosodic"]
    
    # 4. Validation Checks
    print("\n=== FEATURE MATRIX VALIDATION ===")
    missing_sum = feat_df.isnull().sum().sum()
    inf_count = np.isinf(feat_df.select_dtypes(include=[np.number]).values).sum()
    
    print(f"Total missing values: {missing_sum}")
    print(f"Total infinite values: {inf_count}")
    print(f"Total features created: {len(feat_df.columns) - 6} input features + 4 targets + 2 IDs.")
    
    assert missing_sum == 0, "Missing values found in feature matrix!"
    assert inf_count == 0, "Infinite values found in feature matrix!"
    
    # 5. Save Feature Matrix
    out_csv = config.PROCESSED_DATA_DIR / "features_extracted.csv"
    feat_df.to_csv(out_csv, index=False)
    print(f"Saved feature matrix to: {out_csv}")
    print(f"Feature matrix shape: {feat_df.shape}")
    
    # 6. Save Feature Dictionary
    feature_meta = {
        "dataset": "features_extracted.csv",
        "total_records": len(feat_df),
        "total_columns": len(feat_df.columns),
        "feature_groups": {
            "identifiers": ["response_id", "speaker_id"],
            "demographic_context": ["age", "gender_M", "device_mobile"] + list(env_dummies.columns),
            "raw_acoustic": ["duration_sec", "noise_level", "energy", "pitch", "mfcc_mean", "mfcc_std", "completeness"],
            "engineered_acoustic": list(eng_df.columns),
            "target_labels": ["final_score", "accuracy", "fluency", "prosodic"]
        }
    }
    
    dict_path = config.METADATA_DIR / "feature_dictionary.json"
    with open(dict_path, "w") as f:
        json.dump(feature_meta, f, indent=2)
    print(f"Saved feature dictionary to: {dict_path}")
    
    return feat_df

if __name__ == "__main__":
    build_features()

