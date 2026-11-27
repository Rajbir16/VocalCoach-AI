"""
Phase 2 Unit Tests
Verifies master dataset creation, audio preprocessing, and text NLP modules.
"""

import os
import json
import pytest
import pandas as pd
import numpy as np
from src.preprocessing.audio_preprocessor import AudioPreprocessor
from src.preprocessing.text_preprocessor import TextPreprocessor
import config

MASTER_CSV = config.PROCESSED_DATA_DIR / "master_spoken_english.csv"
DICT_JSON = config.METADATA_DIR / "dataset_dictionary.json"

def test_master_dataset_existence_and_shape():
    assert os.path.exists(MASTER_CSV), f"Master CSV not found at {MASTER_CSV}"
    df = pd.read_csv(MASTER_CSV)
    assert len(df) == 5245, f"Expected 5,245 records, got {len(df)}"
    assert len(df.columns) == 26, f"Expected 26 columns, got {len(df.columns)}"

def test_master_dataset_integrity():
    df = pd.read_csv(MASTER_CSV)
    assert df.isnull().sum().sum() == 0, "Missing values found in master dataset!"
    assert df["response_id"].duplicated().sum() == 0, "Duplicate response IDs found!"
    assert (df["duration_sec"] > 0).all(), "Non-positive duration detected!"
    assert (df["sample_rate"] == 16000).all(), "Inconsistent sample rate!"
    assert (df["channels"] == 1).all(), "Inconsistent audio channels!"

def test_audio_paths_exist_on_disk():
    df = pd.read_csv(MASTER_CSV)
    # Check first 20 and last 20 audio paths
    sample_paths = df["audio_path"].iloc[:20].tolist() + df["audio_path"].iloc[-20:].tolist()
    for p in sample_paths:
        abs_p = config.BASE_DIR / p
        assert abs_p.exists(), f"Audio file path in CSV does not exist: {abs_p}"

def test_audio_preprocessor_module():
    preprocessor = AudioPreprocessor(target_sr=16000)
    sample_file = str(config.BASE_DIR / "archive" / "WAVE" / "WAVE" / "SPEAKER0001" / "000010011.WAV")
    
    data, sr, duration = preprocessor.load_and_validate(sample_file)
    assert sr == 16000
    assert duration > 0
    assert len(data.shape) == 1
    
    feats = preprocessor.extract_features(data, sr)
    assert "rms_energy" in feats and feats["rms_energy"] > 0
    assert "zero_crossing_rate" in feats and feats["zero_crossing_rate"] >= 0
    assert "silence_ratio" in feats and 0 <= feats["silence_ratio"] <= 1.0
    assert "speaking_duration" in feats and feats["speaking_duration"] <= duration

def test_text_preprocessor_module():
    preprocessor = TextPreprocessor()
    
    sample_text = (
        "Well, um, in my previous project, our team faced a severe challenge with database latency. "
        "My task was to optimize the query execution pipeline. "
        "I implemented an asynchronous caching layer with Redis, which basically reduced latency by 60% "
        "and delivered a highly reliable result."
    )
    
    feats = preprocessor.extract_features(sample_text, duration_sec=30.0)
    
    assert feats["word_count"] > 20
    assert feats["sentence_count"] == 3
    assert feats["filler_word_count"] >= 2  # 'um', 'basically', 'well'
    assert feats["vocabulary_diversity"] > 0
    assert feats["star_score"] == 1.0  # Situation, Task, Action, Result all present
    assert feats["speaking_pace_wpm"] is not None and feats["speaking_pace_wpm"] > 0

def test_metadata_dictionary():
    assert os.path.exists(DICT_JSON), "Dataset dictionary JSON missing"
    with open(DICT_JSON, "r") as f:
        meta = json.load(f)
    assert meta["total_records"] == 5245
    assert meta["total_features"] == 26
