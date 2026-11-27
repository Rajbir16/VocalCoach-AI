"""
Page 10: About Project, Methodology & Viva Guide
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = PROJECT_ROOT / "app"
for p in [str(PROJECT_ROOT), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.components.ui_utils import init_session_state, render_sidebar
except ModuleNotFoundError:
    from components.ui_utils import init_session_state, render_sidebar

init_session_state()
render_sidebar()

st.title("ℹ️ About VocalCoach AI & Project Methodology")
st.markdown("""
**Course:** AI Capstone Project  
**Title:** AI-Powered Personalized Communication & Interview Coach  
**Framework:** Scikit-Learn, Streamlit, SoundFile, SciPy, SHAP
""")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📋 Abstract & Scope", "⚙️ Technical Pipeline", "🎓 Viva Defense Questions"])

with tab1:
    st.markdown("""
    ### Project Abstract
    Effective verbal communication and interview structure are critical determinants of career placement for graduating university students. 
    However, professional human coaching is labor-intensive and cost-prohibitive. 
    
    **VocalCoach AI** introduces an automated, reproducible machine learning system that analyzes both acoustic speech recordings and interview transcripts:
    1. **Acoustic Speech Analysis**: Computes DSP metrics (RMS energy, F0 pitch autocorrelation, spectral centroid, silence ratios, vocal clarity index) to evaluate vocal projection and clarity.
    2. **Linguistic Text Analysis**: Computes Type-Token Ratio (TTR), disfluency density, and STAR compliance.
    3. **Machine Learning Inference**: Predicts overall communication proficiency using GroupKFold-tuned tree ensembles without data leakage.
    4. **Deterministic Coaching Engine**: Provides targeted, actionable practice routines.
    """)
    
    st.markdown("""
    ### Ethical Considerations & Guardrails
    - **No Psychological Claims**: Vocal features (energy, pitch) are treated strictly as physical acoustic measurements, not indicators of personality, honesty, or anxiety.
    - **Data Leakage Prevention**: Models are trained strictly on acoustic features; sub-scores (`accuracy`, `fluency`, `prosodic`) are NEVER used as input features to predict `final_score`.
    - **Speaker Isolation**: All dataset splits and cross-validation folds strictly group by `speaker_id` to prevent acoustic signature memorization.
    """)

with tab2:
    st.markdown("""
    ### End-to-End Pipeline Architecture
    1. **Data Ingestion**: 5,245 WAV files and metadata from Kaggle IoT Spoken English Dataset.
    2. **Preprocessing & DSP**: SoundFile and SciPy audio filtering at 16 kHz mono.
    3. **Feature Engineering**: Creation of composite indicators (`clarity_index`, `snr_proxy`, `pitch_energy_ratio`, `mfcc_spread`).
    4. **Speaker-Grouped Splitting**: 70% Train (174 speakers), 15% Validation (38 speakers), 15% Test (38 speakers).
    5. **Modeling & Tuning**: 5-Fold GroupKFold GridSearchCV on Random Forest Regressor & Gradient Boosting Classifier.
    6. **Explainability**: SHAP TreeExplainer feature importance and residual error analysis.
    7. **Interactive Application**: 10-page Streamlit portal.
    """)

with tab3:
    st.markdown("""
    ### Anticipated Viva Voce Examination Questions
    
    **Q1: How did you ensure your model does not memorize individual speaker voices?**  
    *Answer:* We implemented strict speaker-grouped splitting using Scikit-Learn's `GroupKFold` and `GroupShuffleSplit` on `speaker_id`. The 38 test speakers and 38 validation speakers were completely unseen during training.
    
    **Q2: Why did you not use accuracy, fluency, and prosodic as inputs to predict final_score?**  
    *Answer:* In the dataset, `final_score = (accuracy + fluency + prosodic) / 3.0`. Using them as input features would constitute trivial target leakage ($R^2=1.0$ through arithmetic identity) without learning true acoustic relationships.
    
    **Q3: Why is the recommendation system rule-based rather than an end-to-end neural network?**  
    *Answer:* Pedagogical feedback requires determinism, explainability, and pedagogical validity. An expert rule system guarantees that identical flaws produce consistent, actionable coaching drills.
    """)
