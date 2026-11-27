# Section 2: Problem Statement & Objectives

### Problem Formulation
Candidate evaluation in spoken English communication often relies on ad-hoc, subjective rubrics that exhibit high inter-rater variance. In automated systems, significant technical flaws frequently undermine credibility:
1. **Target Data Leakage**: Naive systems use internal sub-scores (such as accuracy, fluency, and prosodic) to predict an overall score that is fundamentally an arithmetic average of those exact components.
2. **Acoustic Signature Memorization**: Random sample splits place identical speaker voices in both training and test sets, yielding falsely optimistic generalization metrics.
3. **Conflation of Physics with Psychology**: Pseudoscientific assertions that acoustic pitch or energy measures "honesty", "anxiety", or "personality".
4. **Opaque Recommendations**: Hallucinatory generative advice lacking deterministic alignment with measured vocal characteristics.

### Project Objectives
- Ingest and validate the 5,245-utterance Kaggle IoT Spoken English Dataset.
- Implement strict speaker-grouped cross-validation (`GroupKFold`, $k=5$) with zero speaker overlap across Train, Validation, and Test partitions.
- Train baseline and advanced regressors/classifiers using standardized Scikit-Learn pipelines.
- Explain model predictions using SHAP beeswarm and dependence plots.
- Provide a deterministic recommendation engine prescribing targeted exercises.
- Build a 10-page interactive Streamlit web application.
