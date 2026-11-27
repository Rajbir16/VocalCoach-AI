"""
Page 7: Personalized Recommendations & Coaching Drills
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = PROJECT_ROOT / "app"
for p in [str(PROJECT_ROOT), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.components.ui_utils import init_session_state, render_sidebar, get_recommendation_engine
except ModuleNotFoundError:
    from components.ui_utils import init_session_state, render_sidebar, get_recommendation_engine

init_session_state()
render_sidebar()

st.title("💡 Personalized Coaching & Improvement Plan")
st.markdown("Actionable, deterministic recommendations generated from your measured speech and text characteristics.")

report = st.session_state.get("latest_recommendation_report")
engine = get_recommendation_engine()

if not report:
    st.info("No active session recommendation found. Generating demonstration coaching plan based on default evaluation profile.")
    demo_features = {
        "noise_level": 0.65,
        "energy": 0.28,
        "clarity_index": 0.22,
        "duration_sec": 3.0,
        "completeness": 0.45,
        "filler_word_ratio": 0.09,
        "vocabulary_diversity": 0.28,
        "star_score": 0.25,
        "speaking_pace_wpm": 95
    }
    report = engine.generate_recommendations(demo_features, predicted_score=5.4)

st.subheader("📋 Overall Assessment Summary")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Proficiency Tier", report["proficiency_level"].title())
with col2:
    st.metric("Predicted Score", f"{report['predicted_score']:.2f} / 10" if report.get("predicted_score") else "N/A")
with col3:
    st.metric("Issues Requiring Attention", report["num_issues_found"])

st.info(f"**Diagnostic Summary:** {report['overall_assessment']}")

st.markdown("---")

# Strengths
if report.get("strengths"):
    st.subheader("🌟 Recognized Strengths")
    for s in report["strengths"]:
        st.success(f"✔️ {s}")

st.markdown("---")

# Actionable items sorted by severity
st.subheader("🛠️ Prescribed Action Items & Drills")

for rec in report.get("recommendations", []):
    sev = rec.get("severity", "medium").upper()
    cat = rec.get("category", "General")
    
    if sev == "HIGH":
        header_color = "🔴"
    elif sev == "MEDIUM":
        header_color = "🟡"
    else:
        header_color = "🟢"
        
    with st.expander(f"{header_color} [{sev}] {cat}: {rec.get('finding')}", expanded=(sev == "HIGH")):
        st.markdown("**Actionable Steps:**")
        for step in rec.get("advice", []):
            st.markdown(f"- {step}")
            
        st.markdown(f"**🏋️ Target Practice Exercise:**\n> *{rec.get('exercise', 'Practice daily.')}*")
