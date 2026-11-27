"""
Test Suite for Phase 11: End-to-End System Pipeline & Edge Cases
INT395 University Project
"""

import pytest
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import config

from src.preprocessing.audio_preprocessor import AudioPreprocessor
from src.preprocessing.text_preprocessor import TextPreprocessor
from src.features.feature_pipeline import AcousticFeatureEngineer
from src.models.train_models import FEATURE_COLS
from src.recommendations.recommendation_engine import RecommendationEngine

def test_audio_pipeline_edge_cases(tmp_path):
    preprocessor = AudioPreprocessor()
    
    # 1. Non-existent file should raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        preprocessor.load_and_validate("non_existent_audio_file.wav")
        
    # 2. Corrupt or zero-length audio
    empty_file = tmp_path / "empty.wav"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError):
        preprocessor.load_and_validate(str(empty_file))

def test_text_pipeline_edge_cases():
    text_prep = TextPreprocessor()
    
    # 1. Empty or None string
    empty_res = text_prep.extract_features("")
    assert empty_res["word_count"] == 0
    assert empty_res["filler_word_count"] == 0
    assert empty_res["vocabulary_diversity"] == 0.0
    
    # 2. Heavy filler text
    filler_text = "Um uh like you know actually um basically literally"
    filler_res = text_prep.extract_features(filler_text)
    assert filler_res["filler_word_count"] >= 5
    assert filler_res["filler_word_ratio"] > 0.50

def test_end_to_end_prediction_flow():
    """Verify full feature extraction -> model inference -> coaching flow."""
    # 1. Load models
    reg_model = joblib.load(config.MODELS_DIR / "tuned_best_regressor.joblib")
    cls_model = joblib.load(config.MODELS_DIR / "tuned_best_classifier.joblib")
    engine = RecommendationEngine()
    
    # 2. Synthetic feature vector
    input_features = {
        "noise_level": 0.22,
        "energy": 0.65,
        "pitch": 180.0,
        "mfcc_mean": 4.5,
        "mfcc_std": 1.2,
        "duration_sec": 4.0,
        "completeness": 0.85,
        "snr_proxy": 0.65 / 0.22,
        "clarity_index": 0.65 * (1.0 - 0.22),
        "pitch_energy_ratio": 180.0 / 65.0,
        "mfcc_spread": 1.2 / 4.5,
        "pace_proxy": 4.0 / 0.85,
        "age": 21.0,
        "gender_M": 1.0,
        "device_mobile": 1.0,
        "env_home": 1.0,
        "env_lab": 0.0,
        "env_outdoor": 0.0
    }
    
    X = pd.DataFrame([input_features])[FEATURE_COLS]
    
    # 3. Predict
    pred_score = float(reg_model.predict(X)[0])
    pred_fluency = int(cls_model.predict(X)[0])
    
    assert 1.0 <= pred_score <= 10.0
    assert pred_fluency in [3, 4, 5, 6, 7, 8]
    
    # 4. Generate recommendations
    report = engine.generate_recommendations(input_features, predicted_score=pred_score)
    assert "overall_assessment" in report
    assert "proficiency_level" in report
    assert isinstance(report["recommendations"], list)
