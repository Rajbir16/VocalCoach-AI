"""
Test Suite for Phase 8: Model Evaluation & Explainability
INT395 University Project
"""

import os
import json
import pytest
from pathlib import Path
import config

def test_phase8_evaluation_report_exists():
    report_path = config.REPORTS_DIR / "phase8_evaluation_report.json"
    assert report_path.exists(), f"Phase 8 evaluation report not found at {report_path}"
    
    with open(report_path, "r") as f:
        data = json.load(f)
        
    assert "regression" in data
    assert "classification" in data
    assert "error_analysis" in data
    
    # Check regression metrics on held-out test set
    reg = data["regression"]
    assert "MAE" in reg and reg["MAE"] < 0.20
    assert "R2" in reg and reg["R2"] > 0.90
    
    # Check classification metrics on held-out test set
    cls_m = data["classification"]
    assert "Accuracy" in cls_m and cls_m["Accuracy"] > 0.90
    assert "Macro_F1" in cls_m and cls_m["Macro_F1"] > 0.85

def test_phase8_figures_exist():
    fig_dir = config.REPORTS_DIR / "figures"
    expected_figures = [
        "08_confusion_matrix_test.png",
        "08_regression_residuals_test.png",
        "08_shap_summary_plot.png",
        "08_shap_bar_plot.png",
        "08_shap_dependence_clarity_index.png"
    ]
    for fig_name in expected_figures:
        fig_path = fig_dir / fig_name
        assert fig_path.exists(), f"Expected figure {fig_name} missing from {fig_dir}"
        assert fig_path.stat().st_size > 1000, f"Figure {fig_name} is unexpectedly small or empty"

def test_phase8_shap_report_content():
    shap_path = config.REPORTS_DIR / "phase8_shap_report.json"
    assert shap_path.exists(), f"SHAP report missing at {shap_path}"
    
    with open(shap_path, "r") as f:
        data = json.load(f)
        
    assert "feature_importance_ranking" in data
    ranking = data["feature_importance_ranking"]
    assert len(ranking) > 10
    
    # Verify top feature is acoustic clarity or energy related
    top_feature = ranking[0]["feature"]
    assert top_feature in ["clarity_index", "noise_level", "energy", "mfcc_mean", "snr_proxy"]
