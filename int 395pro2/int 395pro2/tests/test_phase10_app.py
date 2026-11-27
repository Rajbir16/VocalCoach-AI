"""
Test Suite for Phase 10: Streamlit App Structure and Components
INT395 University Project
"""

import os
import sys
import importlib
from pathlib import Path
import pytest
import config

APP_DIR = config.BASE_DIR / "app"

def test_app_files_exist():
    """Verify all 10 Streamlit page scripts and entry point exist."""
    assert (APP_DIR / "app.py").exists(), "Main entry point app/app.py is missing"
    
    pages_dir = APP_DIR / "pages"
    assert pages_dir.exists(), "app/pages directory is missing"
    
    expected_pages = [
        "1_Home_Dashboard.py",
        "2_Student_Profile.py",
        "3_Voice_Assessment.py",
        "4_Text_Assessment.py",
        "5_Interview_Practice.py",
        "6_Communication_Analysis.py",
        "7_Recommendations.py",
        "8_Progress_Tracking.py",
        "9_Model_Dashboard.py",
        "10_About_Project.py"
    ]
    
    for page_name in expected_pages:
        page_file = pages_dir / page_name
        assert page_file.exists(), f"Page {page_name} missing from app/pages"
        assert page_file.stat().st_size > 100, f"Page {page_name} appears empty"

def test_ui_utils_load_models():
    """Verify load_models helper successfully retrieves trained models."""
    from app.components.ui_utils import load_models, get_recommendation_engine
    
    reg_model, cls_model = load_models()
    assert reg_model is not None
    assert cls_model is not None
    
    engine = get_recommendation_engine()
    assert engine is not None
