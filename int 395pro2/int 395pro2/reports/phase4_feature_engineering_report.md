# Phase 4: Feature Engineering Report
**Project Title**: AI-Powered Personalized Communication & Interview Coach  
**Course Code**: INT395  
**Date**: November 2026  
**Status**: Completed, Verified & Tested  

---

## 1. Executive Summary

In **Phase 4**, we constructed a feature matrix tailored for machine learning models and NLP assessment. The feature matrix contains 18 distinct input features, 4 verified evaluation targets, and 2 unique identifiers across all 5,245 dataset records.

```
Total Records:           5,245
Total Features:          24 columns (18 Inputs + 4 Targets + 2 Identifiers)
Missing Values:          0
Infinite Values:         0
Engineered Acoustic:     5 Domain-Justified Indicators
NLP & Disfluency Engine: Type-Token Ratio, STAR Structure, Filler Detection, TF-IDF
Pipelines Built:         Scikit-Learn ColumnTransformer Pipeline
```

---

## 2. Feature Matrix Architecture

The feature matrix is saved in `data/processed/features_extracted.csv` with metadata documented in `data/metadata/feature_dictionary.json`:

| Feature Group | Column Names | Definition & Justification |
|---|---|---|
| **Identifiers** | `response_id`, `speaker_id` | Record tracing and speaker-grouped cross-validation |
| **Demographics & Context** | `age`, `gender_M`, `device_mobile`, `env_classroom`, `env_lab`, `env_outdoor` | Contextual and environmental indicators |
| **Raw Acoustic** | `duration_sec`, `noise_level`, `energy`, `pitch`, `mfcc_mean`, `mfcc_std`, `completeness` | Physical measurements extracted from audio signals |
| **Engineered Acoustic** | `snr_proxy` | Ratio of signal energy to noise level: $\frac{\text{energy}}{\text{noise\_level} + \epsilon}$ ($r = +0.551$ with `final_score`) |
| | `clarity_index` | Energy attenuated by ambient noise: $\text{energy} \times (1 - \text{noise\_level})$ ($r = +0.704$ with `final_score`) |
| | `pitch_energy_ratio` | Dynamic balance of vocal pitch to sound pressure |
| | `mfcc_spread` | Coefficient of spectral variation: $\frac{\text{mfcc\_std}}{\text{mfcc\_mean} + \epsilon}$ |
| | `pace_proxy` | Duration normalized by prompt completion ratio |
| **Target Labels** | `final_score`, `accuracy`, `fluency`, `prosodic` | Strictly excluded from input features to prevent leakage |

---

## 3. NLP Feature Extraction for Interview Responses

In `src/features/nlp_features.py` and `src/preprocessing/text_preprocessor.py`, we implemented:
- **Disfluency Preservation**: Identifies filler words (`um`, `uh`, `like`, `you know`, `actually`, `basically`, etc.) without altering the text.
- **Vocabulary Diversity**: Computes Type-Token Ratio (TTR) measuring lexical richness.
- **Pace Analysis**: Calculates Words Per Minute (WPM) when paired with audio duration.
- **STAR Interview Compliance**: Automatically detects Situation, Task, Action, and Result indicators for structured behavioral interview coaching.
- **TF-IDF Vectorization**: 50-dimensional unigram/bigram semantic representations.

---

## 4. Acoustic Proxies & Methodological Limitations

> [!NOTE]
> **Limitations of Acoustic Proxies**:
> In accordance with university research ethics, acoustic features (`pitch`, `energy`, `clarity_index`, `mfcc_spread`) represent physical speech properties, not direct psychological traits like "confidence" or "personality." Pitch variability and vocal energy correlate with vocal projection and acoustic clarity, but cannot measure intent. Our communication coach strictly reports measured acoustic parameters and rubric alignment rather than psychoanalytic assumptions.

