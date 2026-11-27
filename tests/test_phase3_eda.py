"""
Phase 3 Unit Tests
Verifies EDA figures generation, statistical summaries, and correlation integrity.
"""

import os
import json
import pytest
import config

REPORTS_DIR = config.REPORTS_DIR
FIGURES_DIR = REPORTS_DIR / "figures"
EDA_JSON = REPORTS_DIR / "eda_summary.json"
EDA_MD = REPORTS_DIR / "phase3_eda_report.md"

EXPECTED_FIGURES = [
    "01_target_distributions.png",
    "02_audio_duration_distribution.png",
    "03_acoustic_feature_distributions.png",
    "04_correlation_heatmap.png",
    "05_speaker_distribution.png",
    "06_environment_and_device_impact.png"
]

def test_all_eda_figures_exist_and_non_empty():
    assert FIGURES_DIR.exists(), f"Figures directory missing at {FIGURES_DIR}"
    for fig_name in EXPECTED_FIGURES:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.exists(), f"Expected EDA figure missing: {fig_name}"
        assert fig_path.stat().st_size > 20000, f"Figure file suspiciously small: {fig_name}"

def test_eda_summary_metrics():
    assert os.path.exists(EDA_JSON), "EDA summary JSON missing"
    with open(EDA_JSON, "r") as f:
        data = json.load(f)
        
    ds = data["dataset_size"]
    assert ds["total_recordings"] == 5245
    assert ds["total_speakers"] == 250
    assert ds["missing_values"] == 0
    assert ds["duplicate_records"] == 0
    
    dur = data["duration_statistics"]
    assert 1.0 < dur["min_sec"] < 2.0
    assert 15.0 < dur["max_sec"] < 25.0
    assert 3.5 < dur["mean_sec"] < 4.5
    
    spk = data["speaker_distribution"]
    assert spk["total_speakers"] == 250
    assert spk["min_utterances"] >= 5
    assert spk["max_utterances"] <= 40
    assert 18.0 < spk["mean_utterances"] < 23.0

def test_correlation_integrity():
    with open(EDA_JSON, "r") as f:
        data = json.load(f)
        
    corr = data["target_correlations_with_final_score"]
    # noise_level should be negatively correlated with score
    assert corr["noise_level"] < -0.5, f"Expected strong negative noise correlation, got {corr['noise_level']}"
    # energy should be positively correlated with score
    assert corr["energy"] > 0.4, f"Expected positive energy correlation, got {corr['energy']}"
    # demographic fairness: age should have near-zero correlation
    assert abs(corr["age"]) < 0.05, f"Demographic age should have negligible correlation, got {corr['age']}"

def test_eda_report_exists():
    assert os.path.exists(EDA_MD), "EDA markdown report missing"
    with open(EDA_MD, "r", encoding="utf-8") as f:
        content = f.read()
    assert "Executive Summary" in content
    assert "Correlation Analysis" in content
    assert "Speaker Distribution" in content

