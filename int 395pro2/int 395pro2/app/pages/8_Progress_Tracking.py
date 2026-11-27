"""
Page 8: Longitudinal Progress Tracking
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

init_session_state()
render_sidebar()

st.title("📈 Longitudinal Progress Tracking")
st.markdown("Track candidate score evolution, frequency of weaknesses, and multi-session skill improvement.")

student_id = st.session_state["current_student_id"]
engine = get_recommendation_engine()
summary = engine.get_progress_summary(student_id)
history = engine.load_student_history(student_id)

if len(history) < 2:
    st.info(f"Student `{student_id}` currently has {len(history)} recorded sessions. Demonstrating progress trajectory with synthetic progression curve.")
    
    # Synthetic demo data for illustration
    demo_sessions = pd.DataFrame([
        {"Session": 1, "Timestamp": "2026-11-01", "Final Score": 5.2, "Issues Found": 5, "Clarity Index": 0.28},
        {"Session": 2, "Timestamp": "2026-11-04", "Final Score": 5.8, "Issues Found": 4, "Clarity Index": 0.35},
        {"Session": 3, "Timestamp": "2026-11-08", "Final Score": 6.4, "Issues Found": 3, "Clarity Index": 0.42},
        {"Session": 4, "Timestamp": "2026-11-12", "Final Score": 6.9, "Issues Found": 2, "Clarity Index": 0.51},
        {"Session": 5, "Timestamp": "2026-11-16", "Final Score": 7.4, "Issues Found": 1, "Clarity Index": 0.60}
    ])
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Score Improvement Trajectory")
        fig_score = px.line(demo_sessions, x="Session", y="Final Score", markers=True, title="Predicted Score Over Time")
        fig_score.update_layout(yaxis_range=[4.0, 9.0])
        st.plotly_chart(fig_score, use_container_width=True)
        
    with c2:
        st.subheader("Weakness Reduction Trend")
        fig_issues = px.bar(demo_sessions, x="Session", y="Issues Found", title="Identified Flaws Count per Session", color="Issues Found")
        st.plotly_chart(fig_issues, use_container_width=True)
        
    st.dataframe(demo_sessions, hide_index=True, use_container_width=True)
else:
    st.success(f"Loaded **{len(history)}** real recorded sessions for `{student_id}`.")
    
    records = []
    for idx, h in enumerate(history):
        records.append({
            "Session": idx + 1,
            "Timestamp": h.get("timestamp", f"Session {idx+1}")[:10],
            "Final Score": h.get("predicted_score"),
            "Issues Found": h.get("num_issues_found", 0),
            "Proficiency Level": h.get("proficiency_level", "N/A").title()
        })
    df_prog = pd.DataFrame(records)
    
    c1, c2 = st.columns(2)
    with c1:
        fig_score = px.line(df_prog, x="Session", y="Final Score", markers=True, title="Score Trajectory")
        st.plotly_chart(fig_score, use_container_width=True)
    with c2:
        fig_issues = px.bar(df_prog, x="Session", y="Issues Found", title="Remaining Weakness Areas")
        st.plotly_chart(fig_issues, use_container_width=True)
        
    st.dataframe(df_prog, hide_index=True, use_container_width=True)

st.markdown("---")
st.subheader(f"📋 Session Answers & Speech Transcripts Archive (`{student_id}`)")
for idx, h in enumerate(reversed(history)):
    session_num = len(history) - idx
    s_mode = h.get("session_type", "Assessment Session")
    s_score = h.get("predicted_score")
    score_label = f"Score: {s_score:.2f}/10" if s_score is not None else "Completed"
    
    with st.expander(f"Session {session_num} [{s_mode}] — {h.get('timestamp', '')[:16]} — {score_label}", expanded=(idx == 0)):
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.markdown(f"**Session Mode:** `{s_mode}`")
            st.markdown(f"**Proficiency Level:** {h.get('proficiency_level', 'N/A').title()}")
        with col_h2:
            if s_score is not None:
                st.metric("Overall Score", f"{s_score:.2f} / 10.0")
            if h.get("grammar_score") is not None:
                st.metric("Grammar & Polish", f"{h['grammar_score']}% Clean")
                
        if h.get("question"):
            st.markdown(f"**Question Asked:**\n> *\"{h['question']}\"*")
        if h.get("response_text"):
            st.markdown(f"**What You Said / Wrote:**\n> *\"{h['response_text']}\"*")
            
        if h.get("recommendations"):
            top_rec = h["recommendations"][0]
            st.info(f"💡 **Coaching Feedback:** {top_rec.get('finding')}\n\n*Action Drill:* {top_rec.get('exercise')}")
