"""
Page 1: Home Dashboard
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = PROJECT_ROOT / "app"
for p in [str(PROJECT_ROOT), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.components.ui_utils import init_session_state, render_sidebar, get_recommendation_engine, render_previous_session_card
except ModuleNotFoundError:
    from components.ui_utils import init_session_state, render_sidebar, get_recommendation_engine, render_previous_session_card
import config

init_session_state()
render_sidebar()

st.title("🏠 Executive Overview & Home Dashboard")

student_id = st.session_state["current_student_id"]
engine = get_recommendation_engine()
summary = engine.get_progress_summary(student_id)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Practice Sessions", summary.get("sessions", 0))
with col2:
    latest_score = st.session_state.get("latest_predicted_score")
    st.metric("Latest Proficiency Score", f"{latest_score:.2f} / 10" if latest_score else "Not Evaluated")
with col3:
    st.metric("Proficiency Level", summary.get("latest_level", "New Student").title())
with col4:
    improvement = summary.get("score_improvement")
    st.metric("Score Delta", f"{improvement:+.2f}" if improvement is not None else "N/A")

st.markdown("---")

st.subheader("⏮️ Previous Session Record & Candidate Response")
render_previous_session_card(student_id)

st.markdown("---")

c_left, c_right = st.columns([3, 2])

with c_left:
    st.subheader("🎯 Active Coaching Status")
    latest_rec = st.session_state.get("latest_recommendation_report")
    if latest_rec:
        st.info(f"**Overall Assessment:** {latest_rec['overall_assessment']}")
        st.markdown("**Identified Priority Focus Areas:**")
        for rec in latest_rec.get("recommendations", [])[:3]:
            st.warning(f"**[{rec['severity'].upper()}] {rec['category']}**: {rec['finding']}\n\n*Action:* {rec['exercise']}")
    else:
        st.info("No assessment has been conducted in this active session yet. Go to **Voice Assessment** or **Text Assessment** to begin!")

with c_right:
    st.subheader("📊 Model Performance at a Glance")
    perf_data = pd.DataFrame([
        {"Task": "Proficiency Regression", "Metric": "MAE", "Score": 0.0608, "Status": "Optimal"},
        {"Task": "Proficiency Regression", "Metric": "R² Score", "Score": 0.9657, "Status": "Optimal"},
        {"Task": "Proficiency Banding", "Metric": "Classification Accuracy", "Score": 0.9830, "Status": "Optimal"},
        {"Task": "Proficiency Banding", "Metric": "Macro-F1 Score", "Score": 0.9208, "Status": "Optimal"}
    ])
    st.dataframe(perf_data, hide_index=True, use_container_width=True)
    st.caption("Evaluated on 763 unseen utterances from 38 strictly held-out speakers.")
