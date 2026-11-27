"""
Page 2: Candidate Registration & Profile Management
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import json
from pathlib import Path
from datetime import datetime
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

st.title("👤 Candidate Registration & Profile Center")
st.markdown("Register as a new candidate, sign in to your existing account, or update your interview preparation targets.")

engine = get_recommendation_engine()
curr_id = st.session_state["current_student_id"]
curr_name = st.session_state.get("current_student_name", "Alex Smith")
curr_role = st.session_state.get("current_student_role", "Software Engineer")

tab_login, tab_register, tab_profile, tab_history = st.tabs([
    "🔑 Sign In Existing Candidate",
    "✨ Register New Candidate",
    "⚙️ Active Profile & Goals",
    "📁 Session History Archive"
])

# -------------------------------------------------------------
# TAB 1: SIGN IN
# -------------------------------------------------------------
with tab_login:
    st.subheader("Sign In to Existing Profile")
    registered_students = engine.list_all_students()
    
    if registered_students:
        options = {f"{s.get('name', 'Student')} — ID: {s.get('student_id')} ({s.get('target_role', 'General')})": s for s in registered_students}
        chosen_option = st.selectbox("Select Candidate Account", list(options.keys()))
        
        if st.button("Log In to Account", type="primary", use_container_width=True):
            student_obj = options[chosen_option]
            st.session_state["current_student_id"] = student_obj["student_id"]
            st.session_state["current_student_name"] = student_obj.get("name", "Student")
            st.session_state["current_student_role"] = student_obj.get("target_role", "Software Engineer")
            st.session_state["is_logged_in"] = True
            st.success(f"Welcome back, **{student_obj.get('name')}**! Successfully logged in.")
            st.rerun()
    else:
        st.info("No registered candidates found yet. Register below to create your account!")
        
    st.markdown("---")
    st.markdown("**Or Enter ID Directly:**")
    direct_id = st.text_input("Candidate Student ID", value=curr_id)
    if st.button("Quick Load ID"):
        profile = engine.load_student_profile(direct_id.strip())
        if profile:
            st.session_state["current_student_id"] = profile["student_id"]
            st.session_state["current_student_name"] = profile.get("name", direct_id)
            st.session_state["current_student_role"] = profile.get("target_role", "Software Engineer")
            st.success(f"Loaded profile: {profile.get('name')}")
        else:
            st.session_state["current_student_id"] = direct_id.strip()
            st.session_state["current_student_name"] = direct_id.strip()
            st.info(f"Loaded session with ID: {direct_id.strip()}")
        st.rerun()

# -------------------------------------------------------------
# TAB 2: REGISTER NEW CANDIDATE
# -------------------------------------------------------------
with tab_register:
    st.subheader("Create a New Student / Candidate Profile")
    
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        new_name = st.text_input("Candidate Full Name", placeholder="e.g., Maya Patel")
        new_id = st.text_input("Unique Student / Candidate ID", placeholder="e.g., STU_2026_01")
        new_email = st.text_input("University / Contact Email", placeholder="student@university.edu")
        
    with col_r2:
        new_role = st.selectbox("Primary Target Role",
            [
                "Software Engineer / Developer",
                "Data Scientist / AI Engineer",
                "Product Manager",
                "Management & Business Consultant",
                "Quantitative Analyst",
                "General Placement Interview"
            ])
        new_exp = st.select_slider("Current Experience Level",
            ["Fresher / Pre-Final Year", "Final Year Graduate", "1-2 Years Experience", "3+ Years Professional"])
        prep_timeline = st.selectbox("Interview Timeline", ["Immediate (< 2 weeks)", "1–2 Months", "Ongoing Skill Building"])

    if st.button("🚀 Register & Activate Profile", type="primary", use_container_width=True):
        if not new_name.strip() or not new_id.strip():
            st.error("Please enter both Candidate Full Name and a Unique Student ID.")
        else:
            # Check if student ID already registered
            existing = engine.load_student_profile(new_id.strip())
            profile_data = {
                "student_id": new_id.strip(),
                "name": new_name.strip(),
                "email": new_email.strip(),
                "target_role": new_role,
                "experience_level": new_exp,
                "prep_timeline": prep_timeline,
                "created_at": datetime.now().isoformat(),
                "last_active": datetime.now().isoformat()
            }
            engine.save_student_profile(new_id.strip(), profile_data)
            
            # Switch active session
            st.session_state["current_student_id"] = new_id.strip()
            st.session_state["current_student_name"] = new_name.strip()
            st.session_state["current_student_role"] = new_role
            st.session_state["is_logged_in"] = True
            
            st.success(f"🎉 Candidate profile for **{new_name}** successfully registered and signed in!")
            st.rerun()

# -------------------------------------------------------------
# TAB 3: ACTIVE PROFILE & GOALS
# -------------------------------------------------------------
with tab_profile:
    st.subheader("Current Candidate Status")
    
    c_p1, c_p2 = st.columns(2)
    with c_p1:
        st.write(f"**Name:** {st.session_state.get('current_student_name')}")
        st.write(f"**Candidate ID:** `{st.session_state.get('current_student_id')}`")
        st.write(f"**Target Role:** {st.session_state.get('current_student_role')}")
    with c_p2:
        score_val = st.session_state.get("latest_predicted_score")
        st.metric("Latest Proficiency Score", f"{score_val:.2f} / 10.0" if score_val else "Not Assessed Yet")
        g_val = st.session_state.get("latest_grammar_score")
        st.metric("Grammar & Delivery Quality", f"{g_val}%" if g_val is not None else "Not Assessed")

    st.markdown("---")
    st.subheader("⏮️ Most Recent Session Breakdown")
    render_previous_session_card(curr_id)

# -------------------------------------------------------------
# TAB 4: SESSION HISTORY ARCHIVE
# -------------------------------------------------------------
with tab_history:
    st.subheader(f"Session History Archive for `{curr_id}`")
    history = engine.load_student_history(curr_id)
    
    if history:
        st.write(f"Found **{len(history)}** recorded evaluation sessions:")
        for idx, session in enumerate(reversed(history)):
            session_num = len(history) - idx
            s_mode = session.get("session_type", "Assessment Session")
            s_score = session.get("predicted_score")
            score_text = f"Score: {s_score:.2f}/10" if s_score is not None else "Completed"
            
            with st.expander(f"Session {session_num} ({s_mode}) — {session.get('timestamp', 'Unknown')[:16]} — {score_text}"):
                c_s1, c_s2 = st.columns(2)
                with c_s1:
                    st.write(f"**Session Mode:** `{s_mode}`")
                    st.write(f"**Proficiency Level:** {session.get('proficiency_level', 'N/A').title()}")
                with c_s2:
                    if s_score is not None:
                        st.metric("Overall Score", f"{s_score:.2f} / 10.0")
                    if session.get("grammar_score") is not None:
                        st.metric("Grammar & Polish", f"{session['grammar_score']}% Clean")

                if session.get("question"):
                    st.markdown(f"**Question Asked:**\n> *\"{session['question']}\"*")
                if session.get("response_text"):
                    st.markdown(f"**What You Said / Wrote:**\n> *\"{session['response_text']}\"*")
                    
                st.write(f"**Overall Assessment:** {session.get('overall_assessment', 'N/A')}")
                
                recs = session.get("recommendations", [])
                if recs:
                    st.markdown("**Actionable Prescriptions Assigned:**")
                    for r in recs:
                        st.write(f"- **[{r.get('severity','').upper()}] {r.get('category')}**: {r.get('finding')}")
    else:
        st.info("No assessment sessions recorded for this candidate profile yet. Head to **Voice Assessment** or **Text Assessment** to conduct an evaluation!")
