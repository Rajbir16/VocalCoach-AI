"""
Global Configuration for AI-Powered Personalized Communication & Interview Coach
INT395 University Project
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

ARCHIVE_DIR = BASE_DIR / "archive"
ARCHIVE_CSV = ARCHIVE_DIR / "iot_spoken_english_dataset.csv"
ARCHIVE_WAVE_DIR = ARCHIVE_DIR / "WAVE" / "WAVE"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DOCS_DIR = BASE_DIR / "docs"

# Audio parameters
SAMPLE_RATE = 16000
N_MFCC = 13

# Random seed for reproducibility
RANDOM_SEED = 42

# Target column options
TARGET_FINAL_SCORE = "final_score"
TARGET_FLUENCY = "fluency"
TARGET_ACCURACY = "accuracy"
TARGET_PROSODIC = "prosodic"
TARGET_COMPLETENESS = "completeness"

