"""
Phase 4 Unit Tests
Verifies feature engineering, matrix construction, and Scikit-Learn pipeline.
"""

import os
import json
import pytest
import pandas as pd
import numpy as np
from src.features.feature_pipeline import AcousticFeatureEngineer, create_feature_pipeline
from src.features.nlp_features import ResponseTextFeatureExtractor
import config

FEATURES_CSV = config.PROCESSED_DATA_DIR / "features_extracted.csv"
FEATURE_DICT = config.METADATA_DIR / "feature_dictionary.json"

def test_feature_matrix_exists_and_shape():
    assert os.path.exists(FEATURES_CSV), f"Feature matrix missing at {FEATURES_CSV}"
    df = pd.read_csv(FEATURES_CSV)
    assert len(df) == 5245, f"Expected 5,245 rows, got {len(df)}"
    assert len(df.columns) == 24, f"Expected 24 columns, got {len(df.columns)}"

def test_feature_matrix_integrity():
    df = pd.read_csv(FEATURES_CSV)
    assert df.isnull().sum().sum() == 0, "Missing values found in feature matrix!"
    num_vals = df.select_dtypes(include=[np.number]).values
    assert not np.isinf(num_vals).any(), "Infinite values found in feature matrix!"

def test_engineered_features_validity():
    df = pd.read_csv(FEATURES_CSV)
    expected_eng = ["snr_proxy", "clarity_index", "pitch_energy_ratio", "mfcc_spread", "pace_proxy"]
    for col in expected_eng:
        assert col in df.columns, f"Engineered feature {col} missing!"
        assert (df[col] >= 0).all(), f"Engineered feature {col} has negative values!"
        assert df[col].std() > 0, f"Engineered feature {col} has zero variance!"

def test_acoustic_transformer():
    engineer = AcousticFeatureEngineer()
    sample_df = pd.DataFrame({
        "energy": [0.65, 0.75],
        "noise_level": [0.15, 0.25],
        "pitch": [210, 230],
        "mfcc_mean": [0.55, 0.58],
        "mfcc_std": [0.08, 0.09],
        "duration_sec": [3.5, 4.2],
        "completeness": [0.95, 0.90]
    })
    transformed = engineer.transform(sample_df)
    assert transformed.shape == (2, 5)
    assert "snr_proxy" in transformed.columns
    assert "clarity_index" in transformed.columns

def test_sklearn_column_transformer():
    pipeline = create_feature_pipeline()
    sample_df = pd.DataFrame({
        "noise_level": [0.10, 0.20, 0.30],
        "mfcc_mean": [0.50, 0.55, 0.60],
        "mfcc_std": [0.08, 0.09, 0.10],
        "pitch": [200, 220, 240],
        "energy": [0.60, 0.70, 0.80],
        "duration_sec": [2.5, 3.5, 4.5],
        "age": [20, 22, 24],
        "gender": ["M", "F", "M"],
        "device_type": ["iot_mic", "mobile", "iot_mic"],
        "environment": ["home", "lab", "classroom"]
    })
    
    transformed = pipeline.fit_transform(sample_df)
    assert transformed.shape[0] == 3
    assert transformed.shape[1] >= 10
    assert not np.isnan(transformed).any()

def test_nlp_response_extractor():
    extractor = ResponseTextFeatureExtractor(max_tfidf_features=20)
    text = "In my project, um, I was assigned the task to build a machine learning model. I developed a Random Forest classifier that achieved 92% accuracy."
    
    feats = extractor.extract_linguistic_features(text, duration_sec=20.0)
    assert feats["word_count"] > 10
    assert feats["star_components"]["action"] is True
    assert feats["star_components"]["result"] is True
    
    tfidf_vec = extractor.transform_tfidf(text)
    assert len(tfidf_vec) == 20
    assert np.sum(tfidf_vec) > 0

def test_feature_dictionary():
    assert os.path.exists(FEATURE_DICT), "Feature dictionary JSON missing"
    with open(FEATURE_DICT, "r") as f:
        meta = json.load(f)
    assert meta["total_records"] == 5245
    assert "feature_groups" in meta
    assert len(meta["feature_groups"]["engineered_acoustic"]) == 5

