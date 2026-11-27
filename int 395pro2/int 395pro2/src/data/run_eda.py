"""
Exploratory Data Analysis (EDA) Pipeline (Phase 3)
INT395 University Project

Generates comprehensive statistical summaries and publication-quality figures
saved to reports/figures/.
"""

import os
import sys
import json
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import config

def run_eda():
    print("=== STARTING EXPLORATORY DATA ANALYSIS (PHASE 3) ===")
    
    # Load master dataset
    master_csv = config.PROCESSED_DATA_DIR / "master_spoken_english.csv"
    if not os.path.exists(master_csv):
        raise FileNotFoundError(f"Master dataset not found at {master_csv}")
        
    df = pd.read_csv(master_csv)
    print(f"Loaded master dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    figures_dir = config.REPORTS_DIR / "figures"
    os.makedirs(figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    
    # -------------------------------------------------------------------------
    # 1. Target Label Distributions
    # -------------------------------------------------------------------------
    print("Generating Figure 1: Target Distributions...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    
    # final_score
    sns.histplot(df["final_score"], kde=True, ax=axes[0, 0], color="#2b5c8f", bins=15)
    axes[0, 0].set_title(f"Overall Proficiency (Mean: {df['final_score'].mean():.2f})")
    axes[0, 0].set_xlabel("final_score (5.67 - 8.67)")
    
    # accuracy
    sns.countplot(data=df, x="accuracy", ax=axes[0, 1], palette="Blues_d")
    axes[0, 1].set_title("Pronunciation Accuracy (Scale: 5 - 8)")
    axes[0, 1].set_xlabel("accuracy")
    
    # fluency
    sns.countplot(data=df, x="fluency", ax=axes[0, 2], palette="Greens_d")
    axes[0, 2].set_title("Fluency Sub-Score (Scale: 4 - 8)")
    axes[0, 2].set_xlabel("fluency")
    
    # prosodic
    sns.countplot(data=df, x="prosodic", ax=axes[1, 0], palette="Purples_d")
    axes[1, 0].set_title("Prosody Sub-Score (Scale: 8 - 10)")
    axes[1, 0].set_xlabel("prosodic")
    
    # completeness
    sns.histplot(df["completeness"], kde=True, ax=axes[1, 1], color="#e07a5f", bins=16)
    axes[1, 1].set_title(f"Prompt Completeness (Mean: {df['completeness'].mean():.2f})")
    axes[1, 1].set_xlabel("completeness ratio")
    
    # Boxplot comparison of 3 sub-scores
    subscores = df[["accuracy", "fluency", "prosodic"]]
    sns.boxplot(data=subscores, ax=axes[1, 2], palette="Set2")
    axes[1, 2].set_title("Sub-Score Spread Comparison")
    axes[1, 2].set_ylabel("Score (Integer)")
    
    plt.tight_layout()
    fig1_path = figures_dir / "01_target_distributions.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    
    # -------------------------------------------------------------------------
    # 2. Audio Duration Distribution
    # -------------------------------------------------------------------------
    print("Generating Figure 2: Audio Duration Distribution...")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["duration_sec"], kde=True, color="#1d3557", bins=30, ax=ax)
    mean_dur = df["duration_sec"].mean()
    median_dur = df["duration_sec"].median()
    p95_dur = df["duration_sec"].quantile(0.95)
    
    ax.axvline(mean_dur, color="#e63946", linestyle="--", linewidth=2, label=f"Mean: {mean_dur:.2f}s")
    ax.axvline(median_dur, color="#2a9d8f", linestyle="-", linewidth=2, label=f"Median: {median_dur:.2f}s")
    ax.axvline(p95_dur, color="#f4a261", linestyle=":", linewidth=2, label=f"95th %ile: {p95_dur:.2f}s")
    
    ax.set_title("Audio Recording Duration Distribution (N=5,245)")
    ax.set_xlabel("Duration in Seconds")
    ax.set_ylabel("Utterance Count")
    ax.legend()
    plt.tight_layout()
    fig2_path = figures_dir / "02_audio_duration_distribution.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    
    # -------------------------------------------------------------------------
    # 3. Acoustic Feature Distributions
    # -------------------------------------------------------------------------
    print("Generating Figure 3: Acoustic Feature Distributions...")
    acoustic_cols = ["energy", "pitch", "noise_level", "mfcc_mean", "mfcc_std"]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    
    colors = ["#457b9d", "#e76f51", "#2a9d8f", "#f4a261", "#6a4c93"]
    for i, col in enumerate(acoustic_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color=colors[i], bins=20)
        axes[i].set_title(f"{col}\n(Mean: {df[col].mean():.2f})")
        axes[i].set_xlabel(col)
        
    plt.tight_layout()
    fig3_path = figures_dir / "03_acoustic_feature_distributions.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    
    # -------------------------------------------------------------------------
    # 4. Correlation Heatmap
    # -------------------------------------------------------------------------
    print("Generating Figure 4: Correlation Heatmap...")
    corr_cols = [
        "final_score", "accuracy", "fluency", "prosodic", "completeness",
        "energy", "pitch", "noise_level", "mfcc_mean", "mfcc_std",
        "duration_sec", "age"
    ]
    corr_matrix = df[corr_cols].corr()
    
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr_matrix, mask=mask, cmap=cmap, vmin=-1.0, vmax=1.0,
        center=0, annot=True, fmt=".2f", square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title("Pearson Correlation Matrix (Acoustics, Context & Proficiency Labels)")
    plt.tight_layout()
    fig4_path = figures_dir / "04_correlation_heatmap.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    
    # -------------------------------------------------------------------------
    # 5. Speaker Distribution
    # -------------------------------------------------------------------------
    print("Generating Figure 5: Speaker Utterance Distribution...")
    spk_counts = df["speaker_id"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.histplot(spk_counts, discrete=True, color="#3a86ff", ax=ax)
    ax.axvline(spk_counts.mean(), color="#d90429", linestyle="--", linewidth=2, label=f"Mean: {spk_counts.mean():.1f} per speaker")
    ax.set_title(f"Utterance Count per Speaker (N={len(spk_counts)} Unique Speakers)")
    ax.set_xlabel("Number of Recorded Utterances")
    ax.set_ylabel("Speaker Count")
    ax.legend()
    plt.tight_layout()
    fig5_path = figures_dir / "05_speaker_distribution.png"
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    
    # -------------------------------------------------------------------------
    # 6. Environmental and Device Impact
    # -------------------------------------------------------------------------
    print("Generating Figure 6: Environment and Device Impact...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Environment impact
    sns.boxplot(data=df, x="environment", y="final_score", palette="Blues", ax=axes[0])
    axes[0].set_title("Proficiency Score across Recording Environments")
    axes[0].set_xlabel("Environment")
    axes[0].set_ylabel("final_score")
    
    # Device type impact
    sns.boxplot(data=df, x="device_type", y="final_score", palette="Purples", ax=axes[1])
    axes[1].set_title("Proficiency Score across Device Types")
    axes[1].set_xlabel("Device Type")
    axes[1].set_ylabel("final_score")
    
    plt.tight_layout()
    fig6_path = figures_dir / "06_environment_and_device_impact.png"
    plt.savefig(fig6_path, dpi=300)
    plt.close()
    
    # -------------------------------------------------------------------------
    # Generate EDA Summary Statistics Dictionary
    # -------------------------------------------------------------------------
    eda_summary = {
        "dataset_size": {
            "total_recordings": len(df),
            "total_transcripts": 0,
            "total_speakers": int(df["speaker_id"].nunique()),
            "paired_audio_records": len(df),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_records": int(df.duplicated().sum())
        },
        "duration_statistics": {
            "min_sec": float(df["duration_sec"].min()),
            "max_sec": float(df["duration_sec"].max()),
            "mean_sec": float(round(df["duration_sec"].mean(), 2)),
            "median_sec": float(round(df["duration_sec"].median(), 2)),
            "std_sec": float(round(df["duration_sec"].std(), 2)),
            "p95_sec": float(round(df["duration_sec"].quantile(0.95), 2))
        },
        "speaker_distribution": {
            "total_speakers": 250,
            "min_utterances": int(spk_counts.min()),
            "max_utterances": int(spk_counts.max()),
            "mean_utterances": float(round(spk_counts.mean(), 2)),
            "median_utterances": float(round(spk_counts.median(), 2))
        },
        "target_correlations_with_final_score": {
            k: float(round(v, 4)) for k, v in corr_matrix["final_score"].items()
        }
    }
    
    json_path = config.REPORTS_DIR / "eda_summary.json"
    with open(json_path, "w") as f:
        json.dump(eda_summary, f, indent=2)
        
    print(f"\nEDA Figures saved to: {figures_dir}")
    print(f"EDA Summary JSON saved to: {json_path}")
    return eda_summary

if __name__ == "__main__":
    run_eda()

