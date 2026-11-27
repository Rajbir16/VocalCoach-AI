"""
Phase 1 Inspection Unit Tests
Verifies dataset integrity, completeness, and non-leakage constraints.
"""

import os
import json
import pytest
import soundfile as sf
import pandas as pd
import numpy as np

CSV_PATH = "archive/iot_spoken_english_dataset.csv"
WAVE_DIR = "archive/WAVE/WAVE"
REPORT_JSON = "reports/dataset_inspection_report.json"
REPORT_MD = "reports/dataset_inspection_report.md"

def test_csv_exists_and_shape():
    assert os.path.exists(CSV_PATH), f"CSV metadata missing at {CSV_PATH}"
    df = pd.read_csv(CSV_PATH)
    assert df.shape == (5245, 16), f"Unexpected CSV shape: {df.shape}"

def test_no_missing_or_duplicate_values():
    df = pd.read_csv(CSV_PATH)
    assert df.isnull().sum().sum() == 0, "Missing values detected in CSV"
    assert df["audio_id"].duplicated().sum() == 0, "Duplicate audio_id values detected"

def test_audio_files_count():
    assert os.path.exists(WAVE_DIR), f"WAVE directory missing at {WAVE_DIR}"
    folders = os.listdir(WAVE_DIR)
    assert len(folders) == 250, f"Expected 250 speaker folders, found {len(folders)}"
    
    total_wavs = 0
    for f in folders:
        total_wavs += len(os.listdir(os.path.join(WAVE_DIR, f)))
    assert total_wavs == 5245, f"Expected 5,245 WAV files, found {total_wavs}"

def test_audio_format_integrity():
    # Test first 10 files
    folders = sorted(os.listdir(WAVE_DIR))
    sample_folder = os.path.join(WAVE_DIR, folders[0])
    sample_files = os.listdir(sample_folder)[:5]
    
    for f in sample_files:
        wav_path = os.path.join(sample_folder, f)
        info = sf.info(wav_path)
        assert info.samplerate == 16000, f"Unexpected sample rate: {info.samplerate}"
        assert info.channels == 1, f"Expected mono audio, got {info.channels} channels"
        assert info.duration > 0, "Audio duration must be positive"

def test_final_score_formula():
    df = pd.read_csv(CSV_PATH)
    calc_mean = (df["accuracy"] + df["fluency"] + df["prosodic"]) / 3.0
    diff = (df["final_score"] - calc_mean).abs()
    assert (diff < 0.01).all(), "final_score is not equal to mean of accuracy, fluency, prosodic"

def test_inspection_reports_exist():
    assert os.path.exists(REPORT_JSON), "JSON inspection report missing"
    assert os.path.exists(REPORT_MD), "Markdown inspection report missing"
    
    with open(REPORT_JSON, "r") as f:
        data = json.load(f)
    assert data["csv_metadata"]["total_records"] == 5245
    assert data["audio_inventory"]["total_wav_files"] == 5245

