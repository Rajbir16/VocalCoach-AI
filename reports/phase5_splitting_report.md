# Phase 5: Problem Formulation & Data Splitting Report
**Project Title**: AI-Powered Personalized Communication & Interview Coach  
**Course Code**: INT395  
**Date**: November 2026  
**Status**: Completed, Verified & Tested  

---

## 1. Executive Summary

In **Phase 5**, we formalized the machine learning problem formulation and executed an anti-leakage data splitting strategy:

```
Total Records:           5,245
Total Unique Speakers:   250
Splitting Strategy:      Two-Stage GroupShuffleSplit by speaker_id
Train Set:               3,706 records (70.7%) across 174 speakers
Validation Set:          776 records (14.8%) across 38 speakers
Test Set:                763 records (14.5%) across 38 speakers
Speaker Overlap:         STRICTLY 0 across all splits (Zero Leakage)
Target Means:            Train: 6.874 | Val: 6.919 | Test: 6.903 (Balanced)
```

---

## 2. Machine Learning Problem Formulation

### 2.1 Primary Task: Response-Level Continuous Proficiency Prediction
- **Formulation**: Supervised Regression
- **Target Variable**: `final_score` (continuous scale: 5.67 to 8.67)
- **Justification**:
  - `final_score` is a continuous composite metric reflecting overall spoken English proficiency.
  - Converting continuous scores into arbitrary "Beginner / Intermediate / Advanced" bins causes information loss and introduces subjective boundaries that have no basis in the dataset rubric.
  - Predicting the exact scalar score preserves fine-grained evaluation resolution.

### 2.2 Secondary Task: Speech Fluency Rubric Classification
- **Formulation**: Ordinal / Multi-class Classification
- **Target Variable**: `fluency` (discrete scale: 4, 5, 6, 7, 8)
- **Justification**:
  - Fluency ratings represent discrete evaluator rubric decisions regarding hesitation, pauses, and speech flow.

### 2.3 Strict Anti-Leakage Feature Constraints
- Input features $X$ are strictly limited to the **18 verified acoustic, demographic, and environmental variables**.
- `accuracy`, `fluency`, and `prosodic` are **strictly prohibited** as input features for `final_score` prediction, because `final_score` is an arithmetic combination of those sub-scores.

---

## 3. Grouped Splitting Methodology & Speaker Leakage Audit

To prevent the model from memorizing speaker-specific acoustic signatures (voice biometric overfitting), we implemented a two-stage `GroupShuffleSplit` on `speaker_id`:

```mermaid
flowchart TD
    All["5,245 Records (250 Speakers)"] --> Stage1["Stage 1: GroupShuffleSplit (test_size=0.15)"]
    Stage1 --> Test["Test Set: 763 records (38 Speakers, 14.5%)"]
    Stage1 --> TrainVal["Train+Val: 4,482 records (212 Speakers, 85.5%)"]
    TrainVal --> Stage2["Stage 2: GroupShuffleSplit (test_size=0.1765)"]
    Stage2 --> Train["Train Set: 3,706 records (174 Speakers, 70.7%)"]
    Stage2 --> Val["Validation Set: 776 records (38 Speakers, 14.8%)"]
```

### Mathematical Proof of Zero Overlap:
$$\text{Speakers}_{\text{train}} \cap \text{Speakers}_{\text{val}} = \emptyset \quad (0 \text{ overlap})$$
$$\text{Speakers}_{\text{train}} \cap \text{Speakers}_{\text{test}} = \emptyset \quad (0 \text{ overlap})$$
$$\text{Speakers}_{\text{val}} \cap \text{Speakers}_{\text{test}} = \emptyset \quad (0 \text{ overlap})$$

### Preprocessing & Scaling Isolation Guarantee:
All `StandardScaler` normalizers, encoders, and feature selections will be **fitted exclusively on `train.csv`** and applied downstream via `.transform()` to `val.csv` and `test.csv`. The test set will remain untouched during model selection and tuning.
