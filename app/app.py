"""
Main Application Entry Point — VocalCoach AI
Communication & Interview Coach
"""

import sys
from pathlib import Path

# Add project root and app directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for p in [str(PROJECT_ROOT), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st
try:
    from app.components.ui_utils import init_session_state, render_sidebar, load_models
except ModuleNotFoundError:
    from components.ui_utils import init_session_state, render_sidebar, load_models

st.set_page_config(page_title="VocalCoach AI — Communication Coach",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded")

init_session_state()
render_sidebar()

st.title("🎙️ VocalCoach AI — Communication & Interview Coach")
st.markdown("""
Welcome to **VocalCoach AI**, an automated, machine-learning powered assessment system designed to evaluate spoken English proficiency and interview readiness.
Designed for professional placement and communication coaching.
""")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.info("📊 **Dataset**\n\n5,245 Utterances across 250 Speakers")
with col2:
    st.success("🤖 **ML Model**\nTuned Random Forest (R² = 0.9657, MAE = 0.06)")
with col3:
    st.warning("🎯 **Evaluation**\nMulti-Modal: Audio Acoustic + NLP Text")
with col4:
    st.error("💡 **Coaching**\nDeterministic Rule-Based Recommendations")

st.markdown("---")
st.subheader("🚀 Quick Navigation")

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.markdown("""
    ### 🎙️ Practice & Evaluation
    - **[Page 11: Adaptive Speaking Assessment](Adaptive_Speaking_Assessment)**: 🌟 **New!** Automated 2-stage speaking evaluation, weakness diagnosis, targeted practice, and improvement verification.
    - **[Page 3: Voice Assessment](Voice_Assessment)**: Upload or test audio files for acoustic and ML proficiency scoring.
    - **[Page 4: Text Assessment](Text_Assessment)**: Analyze transcripts for filler words, vocabulary diversity (TTR), and STAR compliance.
    - **[Page 5: Interview Practice](Interview_Practice)**: Interactive interview simulator with behavioral and technical question bank.
    - **[Page 6: Communication Analysis](Communication_Analysis)**: Detailed acoustic prosodic breakdowns and radar visualizations.
    """)

with nav_col2:
    st.markdown("""
    ### 📈 Profiles, Recommendations & Explainability
    - **[Page 2: Student Profile](Student_Profile)**: Manage candidate session profiles and targets.
    - **[Page 7: Recommendations](Recommendations)**: Tailored improvement drills, exercises, and action plans.
    - **[Page 8: Progress Tracking](Progress_Tracking)**: Longitudinal score trajectory and session comparison.
    - **[Page 9: Model Dashboard](Model_Dashboard)**: Full model benchmarks, confusion matrix, and SHAP explainability.
    - **[Page 10: About Project](About_Project)**: Research methodology, architecture, and university viva preparation.
    """)

st.markdown("---")
st.markdown("### 🔍 System Verification Status")
reg_model, cls_model = load_models()
if reg_model is not None and cls_model is not None:
    st.success("✅ Machine Learning Models loaded and ready for live inference.")
else:
    st.error("❌ Machine Learning Models could not be loaded. Check `models/` directory.")
