# Section 3: End-to-End System Architecture

```
[Raw Audio (.wav) & Transcripts]
               │
               ▼
[Acoustic DSP: SoundFile + SciPy]  ──► [NLP Preprocessor: NLTK / Regex]
  - RMS Energy                        - Tokenization & Clean
  - F0 Pitch Autocorrelation          - Disfluency Detection (um, uh)
  - Spectral Centroid                 - STAR Rubric Scoring
  - Silence Ratio                     - Type-Token Ratio (TTR)
               │                                │
               └──────────────┬─────────────────┘
                              ▼
               [Feature Engineering Pipeline]
                 - Clarity Index: energy * (1 - noise)
                 - SNR Proxy: energy / noise
                 - Timbral Spread: mfcc_std / mfcc_mean
                              │
               ┌──────────────┴────────────────┐
               ▼                               ▼
    [Primary Regressor: RF]       [Secondary Classifier: GB]
      Target: final_score           Target: fluency level
      MAE: 0.0608 | R²: 0.9657      Acc: 98.3% | F1: 0.9208
               │                               │
               └──────────────┬────────────────┘
                              ▼
            [Explainable AI Layer: SHAP TreeExplainer]
              - Feature Importance Attribution
              - Dependence Plots
                              │
                              ▼
             [Deterministic Recommendation Engine]
              - Severity-Ranked Action Plans
              - Targeted Practice Drills
                              │
                              ▼
                 [10-Page Streamlit App]
```
