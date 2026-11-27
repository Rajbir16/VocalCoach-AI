# 🎙️ VocalCoach AI — AI-Powered Personalized Communication & Interview Coach
**Course Project: INT395 — Capstone Project in Artificial Intelligence & Machine Learning**

[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60.0-red.svg)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.54.1-brightgreen.svg)](https://shap.readthedocs.io/)
[![Tests Passing](https://img.shields.io/badge/Tests-72%20Passed-success.svg)](tests/)

---

## 📌 Executive Summary & Abstract
Effective verbal communication and structured interview articulation are fundamental competencies required for graduating students entering competitive global job markets. However, human-conducted coaching suffers from severe scalability bottlenecks and evaluation subjectivity.

**VocalCoach AI** is an automated, reproducible, explainable machine learning system that evaluates spoken English proficiency and interview answers. Built upon the **5,245-utterance Kaggle IoT Spoken English Dataset** across 250 distinct speakers, the system extracts physical acoustic DSP features and NLP disfluencies, employs leak-free speaker-grouped machine learning models, explains predictions with SHAP, and delivers targeted coaching through a 10-page interactive Streamlit portal.

---

## 🏆 Key Test Set Results (Held-Out Evaluation)
Evaluated on **763 samples across 38 strictly held-out speakers** (completely unseen during training and hyperparameter tuning):

| Modeling Task | Model Architecture | Metric | Test Set Score | Baseline Comparison |
|---|---|---|:---:|---|
| **Primary Regression** (Target: `final_score`) | **Tuned Random Forest** | **Mean Absolute Error (MAE)** | **`0.0608`** | **87.9% lower error** than Dummy (0.5016) |
| | | **Root Mean Squared Error (RMSE)** | **`0.1083`** | **82.8% lower error** than Dummy (0.6300) |
| | | **Coefficient of Determination ($R^2$)** | **`0.9657`** | **96.57% of variance** explained |
| **Secondary Classification** (Target: `fluency`) | **Tuned Gradient Boosting** | **Accuracy** | **`0.9830`** | **98.30% Accuracy** across fluency bands |
| | | **Macro-F1 Score** | **`0.9208`** | High recall across all classes |
| | | **Weighted-F1 Score** | **`0.9832`** | Robust class-weighted performance |

---

## ⚙️ System Architecture

```
                    [Raw Input: Audio WAV & Interview Transcripts]
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
         [Audio DSP Preprocessor]                  [NLP Text Preprocessor]
         - RMS Energy & Silence Ratio              - Preserved Disfluencies (um, uh)
         - F0 Pitch Autocorrelation                - Vocabulary Diversity (TTR)
         - Spectral Centroid                       - STAR Method Rubric Scoring
                    │                                         │
                    └────────────────────┬────────────────────┘
                                         ▼
                            [Feature Engineering Pipeline]
                             - Vocal Clarity Index
                             - SNR Proxy
                             - MFCC Spectral Spread
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
         [Tuned Random Forest Regressor]           [Tuned Gradient Boosting Classifier]
           Target: final_score (1-10)                Target: fluency band (4-8)
           MAE: 0.0608 | R²: 0.9657                  Accuracy: 98.30%
                    │                                         │
                    └────────────────────┬────────────────────┘
                                         ▼
                     [SHAP Explainable AI: TreeExplainer]
                       - Clarity Index = 77.67% importance
                       - Feature Beeswarm & Dependence Plots
                                         │
                                         ▼
                     [Deterministic Recommendation Engine]
                       - Auditable, rule-based drill generator
                       - Student progress history tracker
                                         │
                                         ▼
                     [10-Page Interactive Streamlit Portal]
```

---

## 🛡️ Methodological Rigor & Anti-Leakage Guardrails
1. **Zero Speaker Leakage**: Grouped strictly on `speaker_id` using `GroupKFold` ($k=5$) and `GroupShuffleSplit`. Train (174 speakers), Validation (38 speakers), and Test (38 speakers) have zero speaker overlap.
2. **Target Leakage Prevention**: In the dataset, `final_score = (accuracy + fluency + prosodic) / 3.0`. These sub-scores were **strictly excluded** from regressor input features.
3. **Physics vs Psychology**: Acoustic energy and pitch are treated strictly as physical audio waveform metrics, avoiding pseudoscientific assertions regarding psychological traits or honesty.
4. **Transparent Transcripts**: Any missing native transcripts are flagged explicitly as `[NO_NATIVE_TRANSCRIPT]`.

---

## 🚀 Quickstart & Reproduction Guide

### 1. Installation
Clone the repository and install requirements:
```bash
pip install -r requirements.txt
```

### 2. Run Complete ML Pipeline (Phases 1 to 8)
```bash
# Phase 1: Verify raw dataset
python src/data/inspect_dataset.py

# Phase 2: Clean and build master dataset
python src/data/prepare_master_dataset.py

# Phase 3: Exploratory Data Analysis & visual charts
python src/data/run_eda.py

# Phase 4: Acoustic & text feature engineering
python src/features/build_features.py

# Phase 5: Speaker-grouped dataset splitting
python src/data/split_data.py

# Phase 6: Baseline & model development
python src/models/train_models.py

# Phase 7: Hyperparameter optimization via GroupKFold
python src/models/tune_hyperparameters.py

# Phase 8: Held-out test set evaluation & SHAP explainability
python src/evaluation/evaluate_models.py
python src/explainability/shap_explainer.py
```

### 3. Run Test Suite (72 Tests)
```bash
pytest tests/ -v
```

### 4. Launch Streamlit Application
```bash
streamlit run app/app.py
```

---

## 📱 Streamlit 11-Page Application Tour
The application is structured into 11 multi-page interfaces:
1. **Home Dashboard** (`app/pages/1_Home_Dashboard.py`): Executive metrics, quick stats, active student status.
2. **Student Profile** (`app/pages/2_Student_Profile.py`): Candidate registration, domain targeting, and historical session archive.
3. **Voice Assessment** (`app/pages/3_Voice_Assessment.py`): Audio upload/dataset selection, live DSP feature extraction, ML inference.
4. **Text Assessment** (`app/pages/4_Text_Assessment.py`): Tokenization, disfluency tracking, Type-Token Ratio, STAR scoring.
5. **Interview Practice** (`app/pages/5_Interview_Practice.py`): Interactive simulator with 12 questions (Behavioral, Technical, Situational).
6. **Communication Analysis** (`app/pages/6_Communication_Analysis.py`): Multi-axis radar charts, vocal dynamics, prosodic distributions.
7. **Recommendations** (`app/pages/7_Recommendations.py`): Severity-ranked actionable improvement plans and practice drills.
8. **Progress Tracking** (`app/pages/8_Progress_Tracking.py`): Longitudinal improvement curves and weakness recurrence charts.
9. **Model Dashboard** (`app/pages/9_Model_Dashboard.py`): Test set confusion matrix, residuals, and SHAP beeswarm plots.
10. **About Project** (`app/pages/10_About_Project.py`): Course info, abstract, methodology, and viva defense guide.
11. **Adaptive Speaking Assessment** (`app/pages/11_Adaptive_Speaking_Assessment.py`): 🌟 **New Feature!** Automated 2-stage speaking evaluation, weakness diagnosis, single 5-minute targeted activity, and before-and-after improvement verification.

---

## 🎯 Feature Spotlight: Adaptive Speaking Assessment & Improvement Verification
VocalCoach AI includes a dedicated closed-loop assessment and verification pipeline:
- **Phase 1: Initial Speaking Assessment**: Standardized interview question (*"Tell me about yourself and explain why you would be a good fit for this position"*). Live microphone capture or WAV upload with format, duration, and signal validation.
- **Phase 2: Multi-Dimensional Audio & Speech Evaluation**:
  - *Fluency*: Speaking rate (WPM), filler-word frequency and rate per minute, pause cadence.
  - *Vocabulary*: Total words, unique words, Type-Token Ratio (TTR) with length-adjusted calibration curve.
  - *Answer Structure*: Introduction, relevant skills & experience, supporting evidence, and conclusive fit scoring.
  - *Vocal Delivery*: Dynamic pitch coefficient of variation ($F_0$), energy modulation coefficient, pause discipline.
- **Phase 3: Empirical Weakness Identification**: Selects the lowest-scoring dimension and extracts measurable numeric evidence.
- **Phase 4: Single Targeted Practice Drill**: Prescribes exactly one achievable 5-minute drill targeting the specific weakness.
- **Phase 5: Second Assessment & Before-and-After Verification**: Standardized second prompt (*"Walk me through your key strengths..."*) evaluated using the identical acoustic and normalization pipeline.
- **Phase 6: Comparative Analytics & Reporting**: Grouped Plotly visual charts, delta scoring, and statistical significance thresholding (distinguishing *Improved*, *No significant change detected*, *Declined*, and *Insufficient evidence*).
- **Persistent Storage**: Backed by a lightweight SQLite database (`data/metadata/speaking_assessments.db`) tracking multi-attempt histories.

---

## 📂 Project Repository Structure
```
int 395pro2/
├── app/                            # 10-Page Streamlit Web Application
│   ├── app.py                      # Main landing page
│   ├── components/                 # Shared UI state & utilities
│   └── pages/                      # Multi-page application scripts (1-10)
├── config.py                       # Global path and random seed configurations
├── data/
│   ├── metadata/                   # Feature dictionaries, split summaries, student history
│   └── processed/                  # Master dataset, features, train/val/test splits
├── docs/                           # 26 Comprehensive University Documentation Files
├── models/                         # Serialized tuned models (.joblib)
├── notebooks/                      # Jupyter notebooks for Phases 1 through 9
├── reports/                        # JSON performance logs & Markdown reports
│   └── figures/                    # Generated high-resolution publication charts
├── requirements.txt                # Pinned project dependencies
├── src/                            # Modular Python source packages
│   ├── data/                       # Ingestion, cleaning, splitting
│   ├── evaluation/                 # Test set evaluation & metrics
│   ├── explainability/             # SHAP TreeExplainer analysis
│   ├── features/                   # Acoustic & NLP transformers
│   ├── models/                     # Model training & GroupKFold tuning
│   ├── preprocessing/              # Audio DSP & text tokenizers
│   └── recommendations/            # Deterministic rule engine & question bank
└── tests/                          # 49 Pytest Unit & Integration Tests
```

---

## 🎓 University Viva Voce Examination Questions & Answers

**Q1: How did you prevent acoustic voice memorization across speakers?**  
*Answer:* We implemented speaker-grouped splitting using `GroupKFold` ($k=5$) and `GroupShuffleSplit` on `speaker_id`. The 38 test speakers and 38 validation speakers were completely unseen during training.

**Q2: Why did you not use accuracy, fluency, and prosodic as inputs to predict final_score?**  
*Answer:* In the dataset, `final_score = (accuracy + fluency + prosodic) / 3.0`. Using them as input features represents trivial target data leakage ($R^2=1.0$ through arithmetic identity) without learning true acoustic relationships.

**Q3: What does SHAP reveal about your model's decision-making?**  
*Answer:* `shap.TreeExplainer` reveals that `clarity_index` (acoustic energy weighted by signal quietness) accounts for 77.67% of predictive importance, followed by `mfcc_mean` (9.80%) and `pitch` (8.69%).

---

## 📄 License & Academic Integrity
Developed for the **INT395 Capstone Project**. All code and documentation are reproducible under the MIT License.
