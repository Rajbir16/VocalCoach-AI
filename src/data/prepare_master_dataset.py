"""
Master Dataset Preparation and Cleaning Pipeline (Phase 2)
INT395 University Project

Creates the master processed dataset mapping raw audio, tabular metadata,
duration measurements, and verified labels.
"""

import os
import sys
import glob
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import soundfile as sf
import pandas as pd
import numpy as np
import config

def prepare_master_dataset():
    print("=== STARTING MASTER DATASET PREPARATION (PHASE 2) ===")
    
    # 1. Load original tabular data
    csv_path = config.ARCHIVE_CSV
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Original CSV not found at {csv_path}")
        
    df_raw = pd.read_csv(csv_path)
    print(f"Loaded raw CSV: {len(df_raw)} records, {len(df_raw.columns)} columns.")
    
    # 2. Collect all verified audio files
    wav_pattern = os.path.join(str(config.ARCHIVE_DIR), "WAVE", "WAVE", "*", "*.WAV")
    wav_files = sorted(glob.glob(wav_pattern))
    print(f"Found {len(wav_files)} WAV files on disk.")
    
    if len(wav_files) != len(df_raw):
        raise ValueError(f"Mismatch: {len(df_raw)} CSV rows vs {len(wav_files)} WAV files!")
        
    # 3. Audio Validation & Duration Extraction
    print("Extracting audio header metadata (sample rate, channels, duration)...")
    durations = []
    sample_rates = []
    channels_list = []
    clean_audio_paths = []
    
    for i, wav_path in enumerate(wav_files):
        # Normalize path to forward slashes for cross-platform reproducibility
        rel_path = os.path.relpath(wav_path, str(config.BASE_DIR)).replace("\\", "/")
        clean_audio_paths.append(rel_path)
        
        info = sf.info(wav_path)
        durations.append(round(info.duration, 3))
        sample_rates.append(info.samplerate)
        channels_list.append(info.channels)
        
    print(f"Extracted metadata for all {len(durations)} files.")
    print(f"Duration range: {min(durations):.2f}s to {max(durations):.2f}s (mean: {np.mean(durations):.2f}s).")
    
    # 4. Construct Master DataFrame
    master_df = pd.DataFrame()
    
    # Standard required academic identifiers
    master_df["response_id"] = df_raw["audio_id"]
    master_df["speaker_id"] = df_raw["speaker_id"]
    master_df["question_id"] = "Q_UNASSIGNED"
    master_df["audio_path"] = clean_audio_paths
    
    # Audio properties
    master_df["duration_sec"] = durations
    master_df["sample_rate"] = sample_rates
    master_df["channels"] = channels_list
    
    # Transcript metadata
    master_df["transcript"] = "[NO_NATIVE_TRANSCRIPT]"
    master_df["transcript_source"] = "not_provided"
    master_df["dataset_source"] = "Kaggle Spoken English Assessment Dataset (IoT Spoken English)"
    
    # Target and label metadata
    master_df["original_proficiency_label"] = df_raw["final_score"]
    master_df["label_type"] = "continuous_score"
    
    # Speaker demographics & recording environment
    master_df["age"] = df_raw["age"]
    master_df["gender"] = df_raw["gender"]
    master_df["device_type"] = df_raw["device_type"]
    master_df["environment"] = df_raw["environment"]
    
    # Original precomputed acoustic features
    master_df["noise_level"] = df_raw["noise_level"]
    master_df["mfcc_mean"] = df_raw["mfcc_mean"]
    master_df["mfcc_std"] = df_raw["mfcc_std"]
    master_df["pitch"] = df_raw["pitch"]
    master_df["energy"] = df_raw["energy"]
    
    # Original evaluation sub-scores
    master_df["accuracy"] = df_raw["accuracy"]
    master_df["fluency"] = df_raw["fluency"]
    master_df["prosodic"] = df_raw["prosodic"]
    master_df["completeness"] = df_raw["completeness"]
    master_df["final_score"] = df_raw["final_score"]
    
    # 5. Data Cleaning & Validation Checks
    print("\n=== DATA CLEANING & VALIDATION ===")
    missing_count = int(master_df.isnull().sum().sum())
    duplicate_rows = int(master_df.duplicated().sum())
    duplicate_responses = int(master_df["response_id"].duplicated().sum())
    
    print(f"Total missing values: {missing_count}")
    print(f"Duplicate rows: {duplicate_rows}")
    print(f"Duplicate response IDs: {duplicate_responses}")
    
    assert missing_count == 0, "Missing values detected in master dataset!"
    assert duplicate_responses == 0, "Duplicate response IDs detected!"
    assert (master_df["duration_sec"] > 0).all(), "Zero or negative duration detected!"
    
    # 6. Save Processed Master Dataset
    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    out_csv = config.PROCESSED_DATA_DIR / "master_spoken_english.csv"
    master_df.to_csv(out_csv, index=False)
    print(f"\nMaster dataset saved to: {out_csv}")
    print(f"Final shape: {master_df.shape}")
    
    # 7. Generate Data Dictionary Metadata
    data_dict = {
        "dataset_name": "AI Communication & Spoken English Master Dataset",
        "total_records": len(master_df),
        "total_features": len(master_df.columns),
        "columns": {}
    }
    
    for col in master_df.columns:
        dtype = str(master_df[col].dtype)
        sample_val = master_df[col].iloc[0]
        data_dict["columns"][col] = {
            "dtype": dtype,
            "sample_value": str(sample_val),
            "missing_count": int(master_df[col].isnull().sum()),
            "unique_count": int(master_df[col].nunique())
        }
        
    os.makedirs(config.METADATA_DIR, exist_ok=True)
    dict_path = config.METADATA_DIR / "dataset_dictionary.json"
    with open(dict_path, "w") as f:
        json.dump(data_dict, f, indent=2)
    print(f"Data dictionary saved to: {dict_path}")
    
    return master_df

if __name__ == "__main__":
    prepare_master_dataset()
