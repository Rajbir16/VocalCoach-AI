"""
Grouped Train-Validation-Test Splitting Pipeline (Phase 5)
INT395 University Project

Splits dataset by speaker_id (70% Train, 15% Val, 15% Test) to guarantee
zero speaker leakage across splits.
"""

import os
import sys
import json
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import config

def split_dataset():
    print("=== STARTING PROBLEM FORMULATION & DATA SPLITTING (PHASE 5) ===")
    
    features_csv = config.PROCESSED_DATA_DIR / "features_extracted.csv"
    if not os.path.exists(features_csv):
        raise FileNotFoundError(f"Feature matrix not found at {features_csv}")
        
    df = pd.read_csv(features_csv)
    total_records = len(df)
    unique_speakers = df["speaker_id"].unique()
    n_speakers = len(unique_speakers)
    
    print(f"Loaded feature matrix: {total_records} records across {n_speakers} unique speakers.")
    
    # -------------------------------------------------------------------------
    # Two-Stage GroupShuffleSplit:
    # Stage 1: 85% (Train + Val) vs 15% (Test) -> approx 213 vs 37 speakers
    # Stage 2: From 85%, split ~82.35% Train (70% total) vs ~17.65% Val (15% total)
    # -------------------------------------------------------------------------
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=config.RANDOM_SEED)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df["speaker_id"]))
    
    train_val_df = df.iloc[train_val_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    
    # In stage 2, 0.15 / 0.85 = 0.17647 for validation split
    val_rel_size = 0.15 / 0.85
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_rel_size, random_state=config.RANDOM_SEED)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["speaker_id"]))
    
    train_df = train_val_df.iloc[train_idx].copy().reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].copy().reset_index(drop=True)
    
    # -------------------------------------------------------------------------
    # Verify Absolute Speaker Isolation (Zero Leakage)
    # -------------------------------------------------------------------------
    train_spks = set(train_df["speaker_id"])
    val_spks = set(val_df["speaker_id"])
    test_spks = set(test_df["speaker_id"])
    
    train_val_overlap = train_spks.intersection(val_spks)
    train_test_overlap = train_spks.intersection(test_spks)
    val_test_overlap = val_spks.intersection(test_spks)
    
    print("\n=== SPEAKER LEAKAGE AUDIT ===")
    print(f"Train speakers: {len(train_spks)} ({len(train_df)} utterances, {len(train_df)/total_records*100:.1f}%)")
    print(f"Val speakers:   {len(val_spks)} ({len(val_df)} utterances, {len(val_df)/total_records*100:.1f}%)")
    print(f"Test speakers:  {len(test_spks)} ({len(test_df)} utterances, {len(test_df)/total_records*100:.1f}%)")
    
    print(f"Train & Val speaker overlap:  {len(train_val_overlap)}")
    print(f"Train & Test speaker overlap: {len(train_test_overlap)}")
    print(f"Val & Test speaker overlap:   {len(val_test_overlap)}")
    
    assert len(train_val_overlap) == 0, "DATA LEAKAGE: Speakers overlap between Train and Val!"
    assert len(train_test_overlap) == 0, "DATA LEAKAGE: Speakers overlap between Train and Test!"
    assert len(val_test_overlap) == 0, "DATA LEAKAGE: Speakers overlap between Val and Test!"
    assert len(train_df) + len(val_df) + len(test_df) == total_records, "Record count mismatch!"
    
    # -------------------------------------------------------------------------
    # Distribution Consistency Check Across Splits
    # -------------------------------------------------------------------------
    print("\n=== TARGET DISTRIBUTION CHECK ===")
    print(f"Train final_score: Mean = {train_df['final_score'].mean():.3f}, Std = {train_df['final_score'].std():.3f}")
    print(f"Val final_score:   Mean = {val_df['final_score'].mean():.3f}, Std = {val_df['final_score'].std():.3f}")
    print(f"Test final_score:  Mean = {test_df['final_score'].mean():.3f}, Std = {test_df['final_score'].std():.3f}")
    
    # -------------------------------------------------------------------------
    # Save Split Files
    # -------------------------------------------------------------------------
    train_path = config.PROCESSED_DATA_DIR / "train.csv"
    val_path = config.PROCESSED_DATA_DIR / "val.csv"
    test_path = config.PROCESSED_DATA_DIR / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\nSaved train set ({len(train_df)} rows) to: {train_path}")
    print(f"Saved val set   ({len(val_df)} rows) to: {val_path}")
    print(f"Saved test set  ({len(test_df)} rows) to: {test_path}")
    
    # -------------------------------------------------------------------------
    # Save Metadata Summary
    # -------------------------------------------------------------------------
    summary = {
        "splitting_strategy": "GroupShuffleSplit",
        "group_key": "speaker_id",
        "random_seed": config.RANDOM_SEED,
        "total_records": total_records,
        "total_speakers": n_speakers,
        "splits": {
            "train": {
                "records": len(train_df),
                "speakers": len(train_spks),
                "percentage_records": round(len(train_df) / total_records * 100, 2),
                "final_score_mean": round(float(train_df["final_score"].mean()), 3),
                "final_score_std": round(float(train_df["final_score"].std()), 3)
            },
            "val": {
                "records": len(val_df),
                "speakers": len(val_spks),
                "percentage_records": round(len(val_df) / total_records * 100, 2),
                "final_score_mean": round(float(val_df["final_score"].mean()), 3),
                "final_score_std": round(float(val_df["final_score"].std()), 3)
            },
            "test": {
                "records": len(test_df),
                "speakers": len(test_spks),
                "percentage_records": round(len(test_df) / total_records * 100, 2),
                "final_score_mean": round(float(test_df["final_score"].mean()), 3),
                "final_score_std": round(float(test_df["final_score"].std()), 3)
            }
        },
        "leakage_audit": {
            "train_val_speaker_overlap": len(train_val_overlap),
            "train_test_speaker_overlap": len(train_test_overlap),
            "val_test_speaker_overlap": len(val_test_overlap),
            "speaker_isolation_verified": True
        }
    }
    
    dict_path = config.METADATA_DIR / "split_summary.json"
    with open(dict_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved split summary to: {dict_path}")
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    split_dataset()
