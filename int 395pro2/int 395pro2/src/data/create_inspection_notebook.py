import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

md_header = """# INT395 University Project: AI-Powered Personalized Communication & Interview Coach
## Notebook 01: Dataset Inspection & Verification (Phase 1)
**Authors**: Senior Machine Learning & NLP Team  
**Dataset**: Spoken English Evaluation Dataset (Archive)  
**Objective**: Systematically inspect and verify raw audio and tabular data without making unverified assumptions.
"""

code_imports = """import os
import glob
import json
import soundfile as sf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid')
print('Environment and libraries loaded successfully.')
"""

code_inventory = """# 1. Enumerate all files in archive
archive_dir = 'archive'
all_files = []
for root, dirs, files in os.walk(archive_dir):
    for f in files:
        all_files.append(os.path.join(root, f))

ext_counts = {}
for f in all_files:
    ext = os.path.splitext(f)[1].upper()
    ext_counts[ext] = ext_counts.get(ext, 0) + 1

print(f'Total files: {len(all_files)}')
print('File extension breakdown:', ext_counts)
"""

code_metadata = """# 2. Inspect tabular metadata
csv_path = 'archive/iot_spoken_english_dataset.csv'
df = pd.read_csv(csv_path)

print(f'Shape: {df.shape}')
print(f'Missing values: {df.isnull().sum().sum()}')
print(f'Duplicate audio_ids: {df["audio_id"].duplicated().sum()}')
print(f'Unique speakers: {df["speaker_id"].nunique()}')
df.info()
"""

code_audio = """# 3. Audio File Verification
wav_files = [f for f in all_files if f.upper().endswith('.WAV')]
print(f'Total WAV files on disk: {len(wav_files)}')

sample_info = []
for p in wav_files[:50]:
    info = sf.info(p)
    sample_info.append({
        'path': p,
        'samplerate': info.samplerate,
        'channels': info.channels,
        'duration': info.duration
    })

sample_df = pd.DataFrame(sample_info)
print(sample_df.describe())
"""

code_targets = """# 4. Target Label Distributions and Composite Check
targets = ['accuracy', 'fluency', 'prosodic', 'completeness', 'final_score']
print(df[targets].describe())

# Verify composite formula: final_score = (accuracy + fluency + prosodic) / 3
calc = (df['accuracy'] + df['fluency'] + df['prosodic']) / 3.0
diff = (df['final_score'] - calc).abs().max()
print(f'Max difference between final_score and mean(acc, flu, pro): {diff:.4f}')
"""

nb.cells = [
    nbf.v4.new_markdown_cell(md_header),
    nbf.v4.new_code_cell(code_imports),
    nbf.v4.new_code_cell(code_inventory),
    nbf.v4.new_code_cell(code_metadata),
    nbf.v4.new_code_cell(code_audio),
    nbf.v4.new_code_cell(code_targets)
]

output_path = Path("notebooks/01_dataset_inspection.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Created notebook:", output_path)

