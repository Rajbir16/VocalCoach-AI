import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

md_header = """# INT395 University Project: AI-Powered Personalized Communication & Interview Coach
## Notebook 03: Exploratory Data Analysis (Phase 3)
**Authors**: Senior Machine Learning & NLP Team  
**Objective**: Comprehensive statistical analysis of recording distributions, acoustic features, speaker utterance patterns, and correlation structures.
"""

code_imports = """import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, "..")
import config

sns.set_theme(style="whitegrid", font_scale=1.05)
print("Libraries loaded successfully.")
"""

code_load = """# 1. Load the Master Dataset
master_csv = config.PROCESSED_DATA_DIR / "master_spoken_english.csv"
df = pd.read_csv(master_csv)

print(f"Dataset Shape: {df.shape}")
print(f"Total Unique Speakers: {df['speaker_id'].nunique()}")
print(f"Total Recordings: {len(df)}")
df.head(3)
"""

code_stats = """# 2. Key Statistical Summaries
print("=== NUMERICAL COLUMNS SUMMARY ===")
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols].describe().T
"""

code_fig1 = """# 3. Target Label Distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

sns.histplot(df["final_score"], kde=True, ax=axes[0, 0], color="#2b5c8f", bins=15)
axes[0, 0].set_title(f"Final Score (Mean: {df['final_score'].mean():.2f})")

sns.countplot(data=df, x="accuracy", ax=axes[0, 1], palette="Blues_d")
axes[0, 1].set_title("Accuracy (Scale 5-8)")

sns.countplot(data=df, x="fluency", ax=axes[0, 2], palette="Greens_d")
axes[0, 2].set_title("Fluency (Scale 4-8)")

sns.countplot(data=df, x="prosodic", ax=axes[1, 0], palette="Purples_d")
axes[1, 0].set_title("Prosody (Scale 8-10)")

sns.histplot(df["completeness"], kde=True, ax=axes[1, 1], color="#e07a5f", bins=16)
axes[1, 1].set_title(f"Completeness (Mean: {df['completeness'].mean():.2f})")

sns.boxplot(data=df[["accuracy", "fluency", "prosodic"]], ax=axes[1, 2], palette="Set2")
axes[1, 2].set_title("Sub-Score Spread Comparison")

plt.tight_layout()
plt.show()
"""

code_fig2 = """# 4. Audio Duration Distribution
fig, ax = plt.subplots(figsize=(10, 4.5))
sns.histplot(df["duration_sec"], kde=True, color="#1d3557", bins=30, ax=ax)
ax.axvline(df["duration_sec"].mean(), color="red", linestyle="--", label=f"Mean: {df['duration_sec'].mean():.2f}s")
ax.axvline(df["duration_sec"].median(), color="teal", linestyle="-", label=f"Median: {df['duration_sec'].median():.2f}s")
ax.set_title("Audio Recording Duration Distribution (N=5,245)")
ax.set_xlabel("Duration (seconds)")
ax.legend()
plt.tight_layout()
plt.show()
"""

code_fig4 = """# 5. Pearson Correlation Heatmap
corr_cols = [
    "final_score", "accuracy", "fluency", "prosodic", "completeness",
    "energy", "pitch", "noise_level", "mfcc_mean", "mfcc_std",
    "duration_sec", "age"
]
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, cmap="coolwarm", vmin=-1.0, vmax=1.0, annot=True, fmt=".2f", square=True)
plt.title("Correlation Heatmap: Acoustics vs. Targets")
plt.tight_layout()
plt.show()
"""

nb.cells = [
    nbf.v4.new_markdown_cell(md_header),
    nbf.v4.new_code_cell(code_imports),
    nbf.v4.new_code_cell(code_load),
    nbf.v4.new_code_cell(code_stats),
    nbf.v4.new_code_cell(code_fig1),
    nbf.v4.new_code_cell(code_fig2),
    nbf.v4.new_code_cell(code_fig4)
]

output_path = Path("notebooks/03_eda.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Created notebook:", output_path)

