import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

md_header = """# INT395 University Project: AI-Powered Personalized Communication & Interview Coach
## Notebook 02: Dataset Cleaning & Preparation (Phase 2)
**Authors**: Senior Machine Learning & NLP Team  
**Objective**: Build a clean, reproducible master dataset mapping audio recordings, exact physical durations, speaker demographics, and verified continuous/rubric labels.
"""

code_imports = """import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, "..")
import config

sns.set_theme(style="whitegrid")
print("Environment and configuration loaded.")
"""

code_load_master = """# 1. Load the Generated Master Processed Dataset
master_csv = config.PROCESSED_DATA_DIR / "master_spoken_english.csv"
df = pd.read_csv(master_csv)

print(f"Master Dataset Shape: {df.shape}")
print(f"Columns ({len(df.columns)}): {list(df.columns)}")
df.head(5)
"""

code_cleaning_audit = """# 2. Data Cleaning Validation Audit
print("=== MISSING VALUE AUDIT ===")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "Zero missing values detected (100% complete).")

print("\\n=== DUPLICATE AUDIT ===")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate response IDs: {df['response_id'].duplicated().sum()}")

print("\\n=== AUDIO INTEGRITY AUDIT ===")
print(f"Valid sample rate (16000 Hz): {(df['sample_rate'] == 16000).all()}")
print(f"Valid channels (mono=1): {(df['channels'] == 1).all()}")
print(f"Duration range: {df['duration_sec'].min():.2f}s - {df['duration_sec'].max():.2f}s (Mean: {df['duration_sec'].mean():.2f}s)")
"""

code_label_audit = """# 3. Label Validation & Class Distribution
label_cols = ["accuracy", "fluency", "prosodic", "completeness", "final_score"]
print(df[label_cols].describe().T)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["duration_sec"], kde=True, ax=axes[0], color="teal")
axes[0].set_title("Audio Duration Distribution (s)")

sns.histplot(df["final_score"], kde=True, ax=axes[1], color="coral")
axes[1].set_title("Final Proficiency Score Distribution")

sns.countplot(data=df, x="fluency", ax=axes[2], palette="viridis")
axes[2].set_title("Fluency Sub-Score Distribution")
plt.tight_layout()
plt.show()
"""

nb.cells = [
    nbf.v4.new_markdown_cell(md_header),
    nbf.v4.new_code_cell(code_imports),
    nbf.v4.new_code_cell(code_load_master),
    nbf.v4.new_code_cell(code_cleaning_audit),
    nbf.v4.new_code_cell(code_label_audit)
]

output_path = Path("notebooks/02_data_cleaning.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Created notebook:", output_path)

