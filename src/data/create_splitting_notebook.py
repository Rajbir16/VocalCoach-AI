import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

md_header = """# INT395 University Project: AI-Powered Personalized Communication & Interview Coach
## Notebook 05: Problem Formulation & Grouped Data Splitting (Phase 5)
**Authors**: Senior Machine Learning & NLP Team  
**Objective**: Formulate regression and classification tasks, implement speaker-grouped splitting (70/15/15), and mathematically verify zero speaker leakage.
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
print("Libraries loaded.")
"""

code_load = """# 1. Load Train, Validation, and Test Sets
train_df = pd.read_csv(config.PROCESSED_DATA_DIR / "train.csv")
val_df = pd.read_csv(config.PROCESSED_DATA_DIR / "val.csv")
test_df = pd.read_csv(config.PROCESSED_DATA_DIR / "test.csv")

print(f"Train set: {train_df.shape[0]} rows, {train_df['speaker_id'].nunique()} speakers ({train_df.shape[0]/5245*100:.1f}%)")
print(f"Val set:   {val_df.shape[0]} rows, {val_df['speaker_id'].nunique()} speakers ({val_df.shape[0]/5245*100:.1f}%)")
print(f"Test set:  {test_df.shape[0]} rows, {test_df['speaker_id'].nunique()} speakers ({test_df.shape[0]/5245*100:.1f}%)")
"""

code_audit = """# 2. Strict Speaker Leakage Audit
train_spks = set(train_df["speaker_id"])
val_spks = set(val_df["speaker_id"])
test_spks = set(test_df["speaker_id"])

print(f"Train & Val speaker overlap:  {len(train_spks.intersection(val_spks))}")
print(f"Train & Test speaker overlap: {len(train_spks.intersection(test_spks))}")
print(f"Val & Test speaker overlap:   {len(val_spks.intersection(test_spks))}")
"""

code_dist = """# 3. Target Distribution Comparison Across Splits
fig, ax = plt.subplots(figsize=(10, 5))
sns.kdeplot(train_df["final_score"], label=f"Train (Mean: {train_df['final_score'].mean():.2f})", color="blue", ax=ax)
sns.kdeplot(val_df["final_score"], label=f"Val (Mean: {val_df['final_score'].mean():.2f})", color="orange", ax=ax)
sns.kdeplot(test_df["final_score"], label=f"Test (Mean: {test_df['final_score'].mean():.2f})", color="green", ax=ax)

ax.set_title("Target Distribution (final_score) Across Isolated Splits")
ax.set_xlabel("final_score")
ax.legend()
plt.tight_layout()
plt.show()
"""

nb.cells = [
    nbf.v4.new_markdown_cell(md_header),
    nbf.v4.new_code_cell(code_imports),
    nbf.v4.new_code_cell(code_load),
    nbf.v4.new_code_cell(code_audit),
    nbf.v4.new_code_cell(code_dist)
]

output_path = Path("notebooks/05_data_splitting.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Created notebook:", output_path)
