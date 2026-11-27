# Phase 2: Dataset Cleaning & Preparation Report
**Project Title**: AI-Powered Personalized Communication & Interview Coach  
**Course Code**: INT395  
**Date**: November 2026  
**Status**: Completed, Verified & Tested  

---

## 1. Executive Summary

In **Phase 2**, we built a clean, reproducible master dataset and implemented foundational signal processing and NLP feature extractors in accordance with the project specification.

### Key Outputs:
- **Master Dataset Created**: `data/processed/master_spoken_english.csv` (5,245 records $\times$ 26 columns).
- **Audio Preprocessing Engine**: `src/preprocessing/audio_preprocessor.py` for audio loading, validation, RMS energy, zero crossing rate, silence ratio, and pitch estimation.
- **Text NLP Engine**: `src/preprocessing/text_preprocessor.py` for tokenization, vocabulary diversity (TTR), disfluency preservation, filler-word detection, and STAR method structural scoring.
- **Data Dictionary**: `data/metadata/dataset_dictionary.json` documenting every feature, data type, unique count, and missing count.
- **Notebook**: `notebooks/02_data_cleaning.ipynb` for university review.
- **Unit Tests**: 12/12 passing unit tests across Phase 1 and Phase 2 (`tests/test_phase2_preparation.py`).

---

## 2. Master Dataset Schema (26 Columns)

| Category | Columns | Description |
|---|---|---|
| **Identifiers** | `response_id`, `speaker_id`, `question_id` | Standard academic keys (`AUD00001` - `AUD05245`, `SPK001` - `SPK250`, `Q_UNASSIGNED`) |
| **Audio File Mapping** | `audio_path`, `duration_sec`, `sample_rate`, `channels` | 1-to-1 verified paths to raw WAV files; measured exact duration (1.59s - 20.41s, mean: 4.10s); 16 kHz mono |
| **Transcript Metadata** | `transcript`, `transcript_source`, `dataset_source` | Strict tagging: `[NO_NATIVE_TRANSCRIPT]`, `not_provided`, Kaggle source |
| **Target & Rubrics** | `original_proficiency_label`, `label_type`, `final_score`, `accuracy`, `fluency`, `prosodic`, `completeness` | Verified continuous and discrete rubric scores |
| **Speaker Demographics** | `age`, `gender`, `device_type`, `environment` | Age (18-25), Gender ('M'/'F'), Device ('iot_mic'/'mobile'), Environment ('home', 'lab', 'classroom', 'outdoor') |
| **Precomputed Acoustic** | `noise_level`, `mfcc_mean`, `mfcc_std`, `pitch`, `energy` | Acoustic features from IoT capture pipeline |

---

## 3. Data Cleaning & Validation Audit

- **Missing Values**: 0 across all 26 columns in `master_spoken_english.csv`.
- **Duplicate Records**: 0 duplicate rows; 0 duplicate `response_id` entries.
- **Audio Physical Validity**: All 5,245 WAV files exist on disk, contain non-zero audio samples, have positive durations, and match the 16,000 Hz single-channel specification.

---

## 4. Problem Encountered & Technical Resolution

- **Issue**: When storing an empty string `""` in the `transcript` column, `pd.read_csv` by default parses empty strings as `NaN`, triggering a missing-value assertion.
- **Resolution**: Replaced the empty string with an explicit, self-documenting token `"[NO_NATIVE_TRANSCRIPT]"` and flagged `transcript_source = "not_provided"`. This strictly adheres to the rule: *"Never treat an ASR-generated transcript as a manually verified transcript... Record transcript source as manual, original dataset transcript or ASR-generated."*

