"""
Phase 5 Unit Tests
Verifies grouped train-validation-test splitting and zero speaker leakage.
"""

import os
import json
import pytest
import pandas as pd
import numpy as np
import config

TRAIN_CSV = config.PROCESSED_DATA_DIR / "train.csv"
VAL_CSV = config.PROCESSED_DATA_DIR / "val.csv"
TEST_CSV = config.PROCESSED_DATA_DIR / "test.csv"
SPLIT_SUMMARY = config.METADATA_DIR / "split_summary.json"

def test_split_files_exist_and_total_count():
    assert os.path.exists(TRAIN_CSV), f"Train CSV missing at {TRAIN_CSV}"
    assert os.path.exists(VAL_CSV), f"Val CSV missing at {VAL_CSV}"
    assert os.path.exists(TEST_CSV), f"Test CSV missing at {TEST_CSV}"
    
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    total = len(train_df) + len(val_df) + len(test_df)
    assert total == 5245, f"Expected 5,245 total rows across splits, got {total}"

def test_zero_speaker_leakage():
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    train_spks = set(train_df["speaker_id"])
    val_spks = set(val_df["speaker_id"])
    test_spks = set(test_df["speaker_id"])
    
    assert len(train_spks.intersection(val_spks)) == 0, "Speaker leakage between Train and Val!"
    assert len(train_spks.intersection(test_spks)) == 0, "Speaker leakage between Train and Test!"
    assert len(val_spks.intersection(test_spks)) == 0, "Speaker leakage between Val and Test!"
    
    total_spks = len(train_spks) + len(val_spks) + len(test_spks)
    assert total_spks == 250, f"Expected 250 unique speakers, got {total_spks}"

def test_split_proportions():
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    train_pct = len(train_df) / 5245.0
    val_pct = len(val_df) / 5245.0
    test_pct = len(test_df) / 5245.0
    
    assert 0.65 <= train_pct <= 0.75, f"Train percentage out of bounds: {train_pct:.2f}"
    assert 0.12 <= val_pct <= 0.18, f"Val percentage out of bounds: {val_pct:.2f}"
    assert 0.12 <= test_pct <= 0.18, f"Test percentage out of bounds: {test_pct:.2f}"

def test_target_distribution_consistency():
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    overall_mean = 6.885
    assert abs(train_df["final_score"].mean() - overall_mean) < 0.1
    assert abs(val_df["final_score"].mean() - overall_mean) < 0.1
    assert abs(test_df["final_score"].mean() - overall_mean) < 0.1

def test_split_summary_json():
    assert os.path.exists(SPLIT_SUMMARY), "Split summary JSON missing"
    with open(SPLIT_SUMMARY, "r") as f:
        meta = json.load(f)
    assert meta["leakage_audit"]["speaker_isolation_verified"] is True
    assert meta["leakage_audit"]["train_val_speaker_overlap"] == 0
    assert meta["leakage_audit"]["train_test_speaker_overlap"] == 0
    assert meta["leakage_audit"]["val_test_speaker_overlap"] == 0
