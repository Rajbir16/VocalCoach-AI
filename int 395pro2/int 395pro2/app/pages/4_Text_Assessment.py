"""
Page 4: Text Response Assessment (NLP & Disfluency Analysis)
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import pandas as pd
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
from src.preprocessing.text_preprocessor import TextPreprocessor
from src.preprocessing.grammar_checker import GrammarChecker
from src.recommendations.recommendation_engine import INTERVIEW_QUESTIONS

init_session_state()
render_sidebar()

st.title("📝 Text Response Assessment & Grammar Analysis")
st.markdown("Evaluate candidate answer transcripts for grammar mistakes, spelling, lexical diversity, filler words, and STAR structure compliance.")

# Display previous session record when opening page before submitting a new one
curr_student_id = st.session_state.get("current_student_id", "STU_DEMO_01")
render_previous_session_card(curr_student_id)
st.markdown("---")

text_preprocessor = TextPreprocessor()
grammar_checker = GrammarChecker()
engine = get_recommendation_engine()

# ---------------------------------------------------------
# SECTION 1: QUESTION SELECTION PROMPT
# ---------------------------------------------------------
st.subheader("📋 Step 1: Select Assessment Question")

cat_choice = st.selectbox("Choose Question Category",
    [
        "Personal Introduction & Background",
        "Behavioral (STAR Method)",
        "Technical Communication",
        "Situational Judgment",
        "Custom Question Prompt"
    ])

sample_answers = {
    "I1": ("Hello, I am a Computer Science graduate specializing in Machine Learning and Software Engineering. "
        "Over the past three years, I have built production-grade full-stack systems and automated evaluation pipelines, "
        "including an AI-driven interview coach using Scikit-Learn and Streamlit. I am passionate about solving practical "
        "engineering challenges, and I am eager to bring my problem-solving skills to your team."),
    "I2": ("I am very excited about this opportunity because your company leads innovation in high-scale AI products. "
        "My background in modular Python development, acoustic DSP processing, and ML model optimization makes me "
        "well-suited to contribute immediately to your product roadmap."),
    "B1": ("In my previous semester project, we faced a critical challenge where our backend API had high response latency. "
        "My assigned task was to identify and eliminate the bottleneck. I analyzed the database query execution plans, "
        "implemented Redis caching, and restructured indexing, which um actually reduced average latency by 45%. "
        "As a result, the application successfully handled high load and our team received the top grade in the course."),
    "B2": ("During a hackathon last year, our team was tasked with building an automated notification system under a 24-hour deadline. "
        "My specific responsibility was building the event-driven queue. I collaborated closely with the frontend developer, "
        "and we delivered the pipeline ahead of schedule. The judges awarded us second place for system reliability."),
    "T1": ("Imagine an API is like a waiter in a restaurant. You are the customer sitting at a table with a menu of options, "
        "and the kitchen represents the backend server and database. The waiter takes your order, brings it to the kitchen, "
        "and returns with your food. In software, an API takes your request, tells the system what to do, and brings back the response."),
    "S1": ("If two managers gave me conflicting priority deadlines, I would first evaluate the urgency and business impact of both tasks. "
        "Next, I would immediately facilitate a brief sync with both managers, presenting the trade-offs and proposing a revised schedule, "
        "ensuring alignment on whichever objective takes precedence.")
}

if cat_choice == "Personal Introduction & Background":
    q_list = INTERVIEW_QUESTIONS.get("introduction", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Introduction Prompt", list(q_map.keys()))
    current_q = q_map[selected_label]
    qid = current_q["id"]
    default_text = sample_answers.get(qid, sample_answers["I1"])
    target_dur = current_q["time_limit_sec"]
    rubric_hint = current_q["expected_structure"]
elif cat_choice == "Behavioral (STAR Method)":
    q_list = INTERVIEW_QUESTIONS.get("behavioral", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Behavioral Question", list(q_map.keys()))
    current_q = q_map[selected_label]
    qid = current_q["id"]
    default_text = sample_answers.get(qid, sample_answers["B1"])
    target_dur = current_q["time_limit_sec"]
    rubric_hint = "STAR: Situation, Task, Action, Result"
elif cat_choice == "Technical Communication":
    q_list = INTERVIEW_QUESTIONS.get("technical", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Technical Question", list(q_map.keys()))
    current_q = q_map[selected_label]
    qid = current_q["id"]
    default_text = sample_answers.get(qid, sample_answers["T1"])
    target_dur = current_q["time_limit_sec"]
    rubric_hint = "Clarity of abstraction, terminology explanation, structured delivery"
elif cat_choice == "Situational Judgment":
    q_list = INTERVIEW_QUESTIONS.get("situational", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Situational Question", list(q_map.keys()))
    current_q = q_map[selected_label]
    qid = current_q["id"]
    default_text = sample_answers.get(qid, sample_answers["S1"])
    target_dur = current_q["time_limit_sec"]
    rubric_hint = "Structured reasoning, trade-off analysis, proactive resolution"
else:
    current_q = {
        "id": "CUSTOM",
        "question": "Custom Candidate Response Assessment",
        "category": "Custom",
        "time_limit_sec": 60
    }
    default_text = sample_answers["B1"]
    target_dur = 60
    rubric_hint = "General communication fluency, grammar, and structural integrity"

# Render Question Card
with st.container():
    st.info(f"""
    **Question Prompt:**  
    ### *"{current_q['question']}"*  
    ⏱️ **Recommended Duration:** ~{target_dur} seconds | 💡 **Target Rubric:** {rubric_hint}
    """)

st.markdown("---")

# ---------------------------------------------------------
# SECTION 2: TRANSCRIPT INPUT & METADATA
# ---------------------------------------------------------
st.subheader("✍️ Step 2: Input Candidate Answer Transcript")

c_meta1, c_meta2 = st.columns(2)
with c_meta1:
    transcript_source = st.radio("Transcript Source Tag", ["Manual Candidate Input", "ASR-Generated (Speech-to-Text)"], horizontal=True)
with c_meta2:
    dur_input = st.number_input("Spoken Duration (seconds, used for WPM speaking pace)", min_value=1.0, max_value=300.0, value=float(target_dur))

user_text = st.text_area("Enter Candidate Response (Disfluencies like 'um', 'uh', 'like' are preserved for accurate scoring):",
    value=default_text,
    height=160)

# ---------------------------------------------------------
# SECTION 3: EVALUATION & NLP SCORING
# ---------------------------------------------------------
if st.button("🔍 Evaluate Candidate Response", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter a response to evaluate.")
    else:
        with st.spinner("Analyzing linguistic features, grammar, filler tokens, and structure..."):
            features = text_preprocessor.extract_features(user_text, duration_sec=dur_input)
            grammar_res = grammar_checker.check_grammar(user_text)
            
            # Compute holistic written delivery score (0 - 10 scale)
            text_delivery_score = round(
                min(10.0, max(1.0, 
                    (grammar_res["grammar_score"] / 10.0) * 0.40 + 
                    (features["vocabulary_diversity"] * 10.0) * 0.25 + 
                    (features["star_score"] * 10.0) * 0.25 + 
                    max(0.0, 1.0 - features["filler_word_ratio"] * 5.0) * 1.0
                )), 2
            )
            
            # Save to session
            st.session_state["latest_nlp_features"] = features
            st.session_state["latest_grammar_score"] = grammar_res["grammar_score"]
            st.session_state["latest_predicted_score"] = text_delivery_score
            
            # Generate recommendations and record in student history
            rec_features = {
                "clarity_index": 0.65,
                "energy": 0.60,
                "noise_level": 0.10,
                "duration_sec": dur_input,
                "filler_word_ratio": features["filler_word_ratio"],
                "vocabulary_diversity": features["vocabulary_diversity"],
                "star_score": features["star_score"],
                "speaking_pace_wpm": features["speaking_pace_wpm"]
            }
            rec_report = engine.generate_recommendations(
                rec_features,
                predicted_score=text_delivery_score,
                question=current_q.get("question", ""),
                response_text=user_text.strip(),
                session_type="Text Assessment",
                grammar_score=grammar_res["grammar_score"]
            )
            st.session_state["latest_recommendation_report"] = rec_report
            engine.save_student_progress(st.session_state["current_student_id"], rec_report)
            
            st.success("🎉 Response Evaluation Complete!")
            st.caption(f"Source Tag: `{transcript_source}` | Preserved Disfluencies: `True` | Question: `{current_q['id']}`")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Overall Score", f"{text_delivery_score:.2f} / 10.0")
            with col2:
                st.metric("Grammar & Phrasing", f"{grammar_res['grammar_score']}% Clean")
            with col3:
                st.metric("Filler Words Detected", features["filler_word_count"])
            with col4:
                st.metric("Vocabulary Diversity (TTR)", f"{features['vocabulary_diversity']:.2f}")
                
            st.markdown("---")
            
            # ---------------------------------------------------------
            # GRAMMARLY-STYLE MISTAKE FEEDBACK SECTION
            # ---------------------------------------------------------
            st.subheader("🔍 Grammar, Spelling & Style Feedback (Grammarly-Style)")
            st.info(f"**Linguistic Polish Summary:** {grammar_res['feedback_summary']}")
            
            if grammar_res["issues"]:
                st.warning(f"⚠️ **{len(grammar_res['issues'])} Writing & Phrasing Opportunities Identified:**")
                for idx, issue in enumerate(grammar_res["issues"], 1):
                    sev_badge = "🔴 Critical" if issue["severity"] == "high" else ("🟡 Phrasing" if issue["severity"] == "medium" else "🔵 Polish")
                    with st.expander(f"{idx}. [{issue['category']}] ({sev_badge}) — Issue near '{issue['detected']}'", expanded=True):
                        st.markdown(f"- **Detected In Answer:** `{issue['detected']}`")
                        st.markdown(f"- **Recommended Replacement:** `{issue['suggestion']}`")
                        st.markdown(f"- **Grammar Principle:** {issue['explanation']}")
                        
                if grammar_res.get("corrected_text") and grammar_res["corrected_text"] != user_text:
                    st.markdown("#### ✨ Suggested Polished Answer (Corrected Version):")
                    st.success(f"> *\"{grammar_res['corrected_text']}\"*")
            else:
                st.success("🎉 **Flawless Grammar & Phrasing!** Zero grammatical errors, typos, or subject-verb agreement mismatches detected.")
                
            st.markdown("---")
            
            r_col1, r_col2 = st.columns(2)
            
            with r_col1:
                st.subheader("🎯 Structure & STAR Compliance")
                star_comps = features["star_components"]
                for comp, found in star_comps.items():
                    if found:
                        st.success(f"✅ **{comp.upper()}**: Present in response")
                    else:
                        st.warning(f"⚠️ **{comp.upper()}**: Not explicitly detected")
                st.caption("A well-structured interview answer explicitly covers Situation, Task, Action, and Result.")
                
            with r_col2:
                st.subheader("⚠️ Disfluency & Speaking Pace")
                fillers = features["detected_fillers"]
                if fillers:
                    filler_df = pd.DataFrame(list(fillers.items()), columns=["Filler Token", "Count"])
                    st.dataframe(filler_df, hide_index=True, use_container_width=True)
                else:
                    st.success("🎉 Zero filler words detected! Excellent vocal fluency.")
                    
                if features.get("speaking_pace_wpm"):
                    st.metric("Estimated Cadence", f"{features['speaking_pace_wpm']:.1f} WPM")
                    if features["speaking_pace_wpm"] > 170:
                        st.warning("Pace is somewhat rapid (> 170 WPM). Aim for 130–160 WPM for maximum clarity.")
                    elif features["speaking_pace_wpm"] < 110:
                        st.warning("Pace is slow (< 110 WPM). Practice connecting sentences smoothly.")
                    else:
                        st.info("Pace is in the optimal interview delivery range (130–160 WPM).")
