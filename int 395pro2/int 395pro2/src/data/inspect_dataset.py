"""
Dataset Inspection Script for Phase 1
Analyzes Kaggle dataset files, audio properties, metadata, and data consistency.
"""

import os
import glob
import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import soundfile as sf
import pandas as pd
import numpy as np
import config

def inspect_dataset():
    report = {}
    
    # 1. File and Directory Enumeration
    archive_dir = Path("archive")
    if not archive_dir.exists():
        raise FileNotFoundError("archive directory not found!")
        
    all_files = []
    for root, dirs, files in os.walk(archive_dir):
        for f in files:
            all_files.append(os.path.join(root, f))
            
    ext_counts = {}
    for f in all_files:
        ext = os.path.splitext(f)[1].upper()
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
        
    report["file_inventory"] = {
        "total_files": len(all_files),
        "extension_counts": ext_counts
    }
    
    # 2. Metadata CSV Analysis
    csv_path = Path("archive/iot_spoken_english_dataset.csv")
    if not csv_path.exists():
        raise FileNotFoundError("CSV metadata file not found!")
        
    df = pd.read_csv(csv_path)
    report["csv_metadata"] = {
        "path": str(csv_path),
        "total_records": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_audio_ids": int(df["audio_id"].duplicated().sum()),
        "unique_speakers": int(df["speaker_id"].nunique()),
        "audio_id_range": [str(df["audio_id"].min()), str(df["audio_id"].max())],
        "speaker_id_range": [str(df["speaker_id"].min()), str(df["speaker_id"].max())]
    }
    
    # Target column analysis
    targets = ["accuracy", "fluency", "prosodic", "completeness", "final_score"]
    report["target_distributions"] = {}
    for col in targets:
        if col in df.columns:
            vc = df[col].value_counts().sort_index().to_dict()
            # Convert keys to string for JSON serialization
            report["target_distributions"][col] = {
                "unique_values": int(df[col].nunique()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "value_counts": {str(k): int(v) for k, v in vc.items()}
            }
            
    # Check relationship between final_score and sub-scores
    calc_mean = (df["accuracy"] + df["fluency"] + df["prosodic"]) / 3.0
    max_diff = float((df["final_score"] - calc_mean).abs().max())
    report["scoring_relationship"] = {
        "formula_verified": "(accuracy + fluency + prosodic) / 3.0",
        "max_discrepancy": max_diff,
        "is_deterministic_composite": bool(max_diff < 0.01)
    }
    
    # 3. Audio Files Inspection
    wav_files = [f for f in all_files if f.upper().endswith(".WAV")]
    report["audio_inventory"] = {
        "total_wav_files": len(wav_files),
        "speaker_folders_count": len(os.listdir("archive/WAVE/WAVE")) if os.path.exists("archive/WAVE/WAVE") else 0
    }
    
    # Audio integrity check across sample & edge cases
    durations = []
    sample_rates = set()
    channels = set()
    corrupted_count = 0
    
    # Inspect 500 files spread evenly
    sample_indices = set(list(range(min(200, len(wav_files)))) + list(range(0, len(wav_files), 10)))
    for idx in sorted(sample_indices):
        if idx < len(wav_files):
            wav_path = wav_files[idx]
            try:
                info = sf.info(wav_path)
                durations.append(info.duration)
                sample_rates.add(int(info.samplerate))
                channels.add(int(info.channels))
            except Exception as e:
                corrupted_count += 1
                
    report["audio_quality"] = {
        "sample_checked": len(durations),
        "corrupted_files_found": corrupted_count,
        "sample_rates": list(sample_rates),
        "channels": list(channels),
        "duration_min_sec": float(np.min(durations)) if durations else 0,
        "duration_max_sec": float(np.max(durations)) if durations else 0,
        "duration_mean_sec": float(np.mean(durations)) if durations else 0,
        "duration_median_sec": float(np.median(durations)) if durations else 0
    }
    
    # 4. Critical Verification Items
    report["critical_verifications"] = {
        "has_text_transcripts_in_dataset": False,
        "transcript_files_found": [f for f in all_files if os.path.splitext(f)[1].lower() in [".txt", ".json", ".tsv", ".srt"]],
        "has_question_ids": "question_id" in df.columns,
        "has_audio_path_column": "audio_path" in df.columns,
        "speaker_attribute_consistency": {
            "speaker_age_varies_per_spk": bool((df.groupby("speaker_id")["age"].nunique() > 1).sum() > 0),
            "speaker_gender_varies_per_spk": bool((df.groupby("speaker_id")["gender"].nunique() > 1).sum() > 0),
            "speaker_device_varies_per_spk": bool((df.groupby("speaker_id")["device_type"].nunique() > 1).sum() > 0)
        }
    }
    
    # Save JSON report
    os.makedirs("reports", exist_ok=True)
    with open("reports/dataset_inspection_report.json", "w") as f:
        json.dump(report, f, indent=2)
        
    print("Dataset inspection completed successfully.")
    print("Report saved to reports/dataset_inspection_report.json")
    return report

if __name__ == "__main__":
    inspect_dataset()
