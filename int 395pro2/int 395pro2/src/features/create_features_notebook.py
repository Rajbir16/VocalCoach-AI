import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

md_header = """# INT395 University Project: AI-Powered Personalized Communication & Interview Coach
## Notebook 04: Feature Engineering (Phase 4)
**Authors**: Senior Machine Learning & NLP Team  
**Objective**: Build domain-justified acoustic indicators, encode demographic/environmental contexts, and construct reusable Scikit-Learn transformers.
"""

code_imports = """import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, "..")
import config
from src.features.feature_pipeline import AcousticFeatureEngineer, create_feature_pipeline
from src.features.nlp_features import ResponseTextFeatureExtractor

sns.set_theme(style="whitegrid")
print("Libraries and feature modules loaded.")
"""

code_load = """# 1. Load Extracted Feature Matrix
features_csv = config.PROCESSED_DATA_DIR / "features_extracted.csv"
feat_df = pd.read_csv(features_csv)

print(f"Feature Matrix Shape: {feat_df.shape}")
print(f"Total Columns ({len(feat_df.columns)}): {list(feat_df.columns)}")
feat_df.head(3)
"""

code_corr = """# 2. Engineered Acoustic Features vs Final Score
eng_cols = ["snr_proxy", "clarity_index", "pitch_energy_ratio", "mfcc_spread", "pace_proxy"]
print("=== CORRELATION OF ENGINEERED FEATURES WITH FINAL SCORE ===")
for col in eng_cols:
    r = feat_df[col].corr(feat_df["final_score"])
    print(f"  • {col:20s}: r = {r:+.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.scatterplot(data=feat_df, x="clarity_index", y="final_score", alpha=0.3, ax=axes[0], color="teal")
axes[0].set_title("Vocal Clarity Index vs Final Score (Positive Correlation)")

sns.scatterplot(data=feat_df, x="snr_proxy", y="final_score", alpha=0.3, ax=axes[1], color="coral")
axes[1].set_title("Signal-to-Noise Ratio Proxy vs Final Score")
plt.tight_layout()
plt.show()
"""

code_nlp_demo = """# 3. NLP Feature Extraction Demonstration
extractor = ResponseTextFeatureExtractor()
sample_response = (
    "In my previous internship, um, our team needed to reduce server response latency. "
    "My task was to identify the performance bottlenecks in the API gateway. "
    "I basically implemented Redis caching and optimized database queries, which improved throughput by 45%."
)

nlp_feats = extractor.extract_linguistic_features(sample_response, duration_sec=25.0)
print("=== EXTRACTED NLP FEATURES ===")
for k, v in nlp_feats.items():
    print(f"  {k}: {v}")
"""

nb.cells = [
    nbf.v4.new_markdown_cell(md_header),
    nbf.v4.new_code_cell(code_imports),
    nbf.v4.new_code_cell(code_load),
    nbf.v4.new_code_cell(code_corr),
    nbf.v4.new_code_cell(code_nlp_demo)
]

output_path = Path("notebooks/04_feature_engineering.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Created notebook:", output_path)

