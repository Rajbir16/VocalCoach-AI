"""
Shared UI Utilities and Helper Functions for Streamlit App
Communication & Interview Coach
"""

import sys
import os
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import config

from src.models.train_models import FEATURE_COLS
from src.recommendations.recommendation_engine import RecommendationEngine, INTERVIEW_QUESTIONS
from src.preprocessing.audio_preprocessor import AudioPreprocessor
from src.preprocessing.text_preprocessor import TextPreprocessor

@st.cache_resource
def load_models():
    """Cached loading of tuned regressor and classifier models."""
    reg_path = config.MODELS_DIR / "tuned_best_regressor.joblib"
    cls_path = config.MODELS_DIR / "tuned_best_classifier.joblib"
    
    if not reg_path.exists() or not cls_path.exists():
        st.error("Tuned models not found in models/ directory. Please run Phase 7 tuning.")
        return None, None
        
    reg_model = joblib.load(reg_path)
    cls_model = joblib.load(cls_path)
    return reg_model, cls_model

@st.cache_resource
def get_recommendation_engine():
    storage = config.DATA_DIR / "metadata" / "students"
    os.makedirs(storage, exist_ok=True)
    return RecommendationEngine(storage_dir=str(storage))

def init_session_state():
    """Initializes standard session state keys."""
    engine = get_recommendation_engine()
    
    if "current_student_id" not in st.session_state:
        st.session_state["current_student_id"] = "STU_DEMO_01"
    if "current_student_name" not in st.session_state:
        st.session_state["current_student_name"] = "Alex Smith"
    if "current_student_role" not in st.session_state:
        st.session_state["current_student_role"] = "Software Engineer"
    if "is_logged_in" not in st.session_state:
        st.session_state["is_logged_in"] = True
        
    # Auto-save demo profile if missing
    demo_profile = engine.load_student_profile("STU_DEMO_01")
    if not demo_profile:
        engine.save_student_profile("STU_DEMO_01", {
            "student_id": "STU_DEMO_01",
            "name": "Alex Smith",
            "target_role": "Software Engineer",
            "experience_level": "Entry-Level / Fresher",
            "created_at": datetime.now().isoformat()
        })
        
    if "latest_audio_features" not in st.session_state:
        st.session_state["latest_audio_features"] = None
    if "latest_nlp_features" not in st.session_state:
        st.session_state["latest_nlp_features"] = None
    if "latest_predicted_score" not in st.session_state:
        st.session_state["latest_predicted_score"] = None
    if "latest_grammar_score" not in st.session_state:
        st.session_state["latest_grammar_score"] = None
    if "latest_recommendation_report" not in st.session_state:
        st.session_state["latest_recommendation_report"] = None

    # Automatically load previous historical session if no assessment conducted in active tab
    last_hist = engine.get_latest_session(st.session_state["current_student_id"])
    if last_hist:
        if st.session_state["latest_predicted_score"] is None and last_hist.get("predicted_score") is not None:
            st.session_state["latest_predicted_score"] = last_hist.get("predicted_score")
        if st.session_state["latest_grammar_score"] is None and last_hist.get("grammar_score") is not None:
            st.session_state["latest_grammar_score"] = last_hist.get("grammar_score")
        if st.session_state["latest_recommendation_report"] is None:
            st.session_state["latest_recommendation_report"] = last_hist


def render_previous_session_card(student_id: str):
    """Renders candidate's previous session score, question, and spoken/written response."""
    engine = get_recommendation_engine()
    last_session = engine.get_latest_session(student_id)
    
    if last_session:
        timestamp_str = last_session.get("timestamp", "Previous")[:16].replace("T", " ")
        st_mode = last_session.get("session_type", "Assessment Session")
        prev_score = last_session.get("predicted_score")
        prev_q = last_session.get("question")
        prev_text = last_session.get("response_text")
        prev_grammar = last_session.get("grammar_score")
        
        header_title = f"⏮️ Previous Session Record ({timestamp_str}) — Score: {prev_score:.2f}/10" if prev_score else f"⏮️ Previous Session Record ({timestamp_str})"
        with st.expander(header_title, expanded=True):
            col_s1, col_s2, col_s3 = st.columns([2, 1, 1])
            with col_s1:
                st.markdown(f"**Session Mode:** `{st_mode}`")
                st.caption(f"Recorded: {timestamp_str}")
            with col_s2:
                if prev_score is not None:
                    st.metric("Previous Score", f"{prev_score:.2f} / 10.0")
            with col_s3:
                if prev_grammar is not None:
                    st.metric("Grammar & Polish", f"{prev_grammar}% Clean")
                    
            if prev_q:
                st.markdown(f"**Question You Answered:**\n> *\"{prev_q}\"*")
                
            if prev_text:
                st.markdown(f"**What You Said / Wrote:**\n> *\"{prev_text}\"*")
                
            if last_session.get("recommendations"):
                top_rec = last_session["recommendations"][0]
                st.info(f"💡 **Key Feedback from Previous Session:** {top_rec.get('finding')}\n\n*Prescribed Exercise:* {top_rec.get('exercise')}")
    else:
        st.info("ℹ️ No previous practice session found for this candidate. Complete a session below to begin tracking your history!")

def render_sidebar():
    """Renders persistent navigation, candidate authentication, and profile sidebar once per script run."""
    # Guard: Ensure sidebar widgets are rendered exactly once per page execution
    ctx = None
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
    except Exception:
        pass

    run_id = getattr(ctx, "script_run_id", None) if ctx else None
    if run_id:
        if st.session_state.get("_sidebar_rendered_run_id") == run_id:
            return
        st.session_state["_sidebar_rendered_run_id"] = run_id
    else:
        # Fallback if scriptrunner context is unavailable
        if st.session_state.get("_sidebar_rendered_flag", False):
            return
        st.session_state["_sidebar_rendered_flag"] = True

    engine = get_recommendation_engine()
    
    with st.sidebar:
        st.title("🎙️ VocalCoach AI")
        st.caption("AI-Powered Communication Coach ")
        st.markdown("---")
        
        # Candidate Profile Card
        curr_id = st.session_state.get("current_student_id", "STU_DEMO_01")
        curr_name = st.session_state.get("current_student_name", "Alex Smith")
        curr_role = st.session_state.get("current_student_role", "Software Engineer")
        
        st.markdown(f"**👤 Active Candidate:**")
        st.success(f"**{curr_name}** (`{curr_id}`)\n\n🎯 Target: *{curr_role}*")
        
        # Expandable Login / Register section
        with st.expander("🔑 Login / Register New Candidate", expanded=False):
            auth_tab1, auth_tab2 = st.tabs(["Sign In", "Register"])
            
            with auth_tab1:
                registered = engine.list_all_students()
                options_map = {}
                for s in registered:
                    label = f"{s.get('name', 'Unknown')} ({s.get('student_id')})"
                    options_map[label] = s
                    
                if options_map:
                    selected_lbl = st.selectbox("Select Existing Account", list(options_map.keys()), key="sb_login_sel")
                    if st.button("Log In", key="btn_signin_existing", use_container_width=True):
                        selected_student = options_map[selected_lbl]
                        st.session_state["current_student_id"] = selected_student["student_id"]
                        st.session_state["current_student_name"] = selected_student.get("name", "Student")
                        st.session_state["current_student_role"] = selected_student.get("target_role", "General")
                        st.session_state["is_logged_in"] = True
                        st.success(f"Logged in as {selected_student.get('name')}!")
                        st.rerun()
                else:
                    manual_id = st.text_input("Enter Student ID to load", value=curr_id, key="manual_sid_input")
                    if st.button("Sign In", key="btn_manual_signin", use_container_width=True):
                        st.session_state["current_student_id"] = manual_id.strip()
                        st.session_state["current_student_name"] = manual_id.strip()
                        st.session_state["is_logged_in"] = True
                        st.rerun()
                        
            with auth_tab2:
                reg_name = st.text_input("Full Name", placeholder="e.g. Maya Patel", key="reg_fullname")
                reg_id = st.text_input("Desired Student ID", placeholder="e.g. STU_2026_01", key="reg_sid")
                reg_role = st.selectbox("Target Role",
                    ["Software Engineer", "Data Scientist / ML Engineer", "Product Manager", "Business Consultant", "General Interview"],
                    key="reg_role_select")
                reg_exp = st.selectbox("Experience Level", ["Entry-Level / Fresher", "Mid-Level", "Senior"], key="reg_exp_select")
                
                if st.button("✨ Register & Sign In", key="btn_register_new", type="primary", use_container_width=True):
                    if not reg_name.strip() or not reg_id.strip():
                        st.warning("Please provide both Name and Student ID.")
                    else:
                        new_profile = {
                            "student_id": reg_id.strip(),
                            "name": reg_name.strip(),
                            "target_role": reg_role,
                            "experience_level": reg_exp,
                            "created_at": datetime.now().isoformat()
                        }
                        engine.save_student_profile(reg_id.strip(), new_profile)
                        st.session_state["current_student_id"] = reg_id.strip()
                        st.session_state["current_student_name"] = reg_name.strip()
                        st.session_state["current_student_role"] = reg_role
                        st.session_state["is_logged_in"] = True
                        st.success(f"🎉 Welcome {reg_name}! Account created and signed in.")
                        st.rerun()
                        
        st.markdown("---")
        st.markdown("**Session Quick Stats:**")
        if st.session_state.get("latest_predicted_score"):
            score = st.session_state["latest_predicted_score"]
            st.metric("Overall Score", f"{score:.2f} / 10.0")
        if st.session_state.get("latest_grammar_score") is not None:
            g_score = st.session_state["latest_grammar_score"]
            st.metric("Grammar & Polish", f"{g_score}%")
        elif st.session_state.get("latest_audio_features"):
            clarity = st.session_state["latest_audio_features"].get("clarity_index", 0.5)
            st.metric("Vocal Clarity", f"{clarity*100:.0f}%")
            
        st.markdown("---")
        st.caption("© 2026 VocalCoach AI Capstone Project")
