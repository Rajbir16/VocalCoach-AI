"""
Page 11: Adaptive Speaking Assessment with Weakness-Driven Personalized Feedback & Improvement Verification
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import tempfile
import os
import uuid
from pathlib import Path
from datetime import datetime
import sys

# Configure Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = PROJECT_ROOT / "app"
for p in [str(PROJECT_ROOT), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.components.ui_utils import init_session_state, render_sidebar, get_recommendation_engine
except ModuleNotFoundError:
    from components.ui_utils import init_session_state, render_sidebar, get_recommendation_engine

from src.evaluation.speaking_assessment_engine import (
    SpeakingAssessmentEngine,
    EVALUATION_QUESTIONS
)
import config

init_session_state()
render_sidebar()

# Instantiate Speaking Assessment Engine (cached per session)
@st.cache_resource
def get_assessment_engine():
    return SpeakingAssessmentEngine()

engine = get_assessment_engine()

# Helper to initialize adaptive assessment session state
def init_adaptive_state():
    if "adaptive_session_id" not in st.session_state:
        st.session_state["adaptive_session_id"] = f"SES_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    if "first_eval_result" not in st.session_state:
        st.session_state["first_eval_result"] = None
    if "first_audio_meta" not in st.session_state:
        st.session_state["first_audio_meta"] = None
    if "first_weakness" not in st.session_state:
        st.session_state["first_weakness"] = None
    if "recommended_activity" not in st.session_state:
        st.session_state["recommended_activity"] = None
    if "second_eval_result" not in st.session_state:
        st.session_state["second_eval_result"] = None
    if "second_audio_meta" not in st.session_state:
        st.session_state["second_audio_meta"] = None
    if "comparison_report" not in st.session_state:
        st.session_state["comparison_report"] = None
    if "persisted_session_loaded" not in st.session_state:
        st.session_state["persisted_session_loaded"] = False

init_adaptive_state()

student_id = st.session_state.get("current_student_id", "STU_DEMO_01")
student_name = st.session_state.get("current_student_name", "Alex Smith")

# =============================================================================
# HEADER & INTRODUCTION (SECTION 1)
# =============================================================================
st.title("🎯 Adaptive Speaking Assessment & Improvement Verification")
st.markdown("""
Welcome to the **Automated Speaking Assessment & Verification Laboratory**.  
This research-grounded module allows you to:
1. **Submit an actual spoken response** to a standard interview question (~60–90 seconds).
2. Receive an **objective multi-dimensional assessment** across *Fluency*, *Vocabulary*, *Answer Structure*, and *Vocal Delivery*.
3. Discover your **single empirical weakness** supported by measurable data.
4. Practise **one targeted 5-minute drill**.
5. Submit a **comparable second recording** and review an empirical **before-and-after comparison report**.
""")

# Option to view past adaptive assessment sessions
past_sessions = engine.storage.load_student_sessions(student_id)
if past_sessions:
    with st.expander(f"📁 Past Adaptive Assessments for {student_name} ({len(past_sessions)} found)", expanded=False):
        for ps in past_sessions:
            c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
            with c1:
                st.caption(f"Session: `{ps['session_id']}` | Date: {ps['updated_at'][:16].replace('T', ' ')}")
                w_name = ps.get("identified_weakness") or "Not evaluated"
                st.markdown(f"**Identified Weakness:** {w_name.title()}")
            with c2:
                s1 = ps.get("first_assessment", {}).get("scoring", {}).get("overall_score")
                st.metric("Initial Score", f"{s1:.1f}/100" if s1 else "N/A")
            with c3:
                s2 = ps.get("second_assessment", {}).get("scoring", {}).get("overall_score")
                st.metric("Second Score", f"{s2:.1f}/100" if s2 else "Pending")
            with c4:
                status = ps.get("comparison_report", {}).get("improvement_status", "Incomplete")
                st.info(f"**Status:** {status}")
            st.divider()

col_s_meta1, col_s_meta2 = st.columns([3, 1])
with col_s_meta1:
    st.info(f"👤 **Active Candidate:** `{student_name}` (`{student_id}`) | 🔖 **Current Session ID:** `{st.session_state['adaptive_session_id']}`")
with col_s_meta2:
    if st.button("🔄 Reset / Start New Session", use_container_width=True):
        st.session_state["adaptive_session_id"] = f"SES_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        st.session_state["first_eval_result"] = None
        st.session_state["first_audio_meta"] = None
        st.session_state["first_weakness"] = None
        st.session_state["recommended_activity"] = None
        st.session_state["second_eval_result"] = None
        st.session_state["second_audio_meta"] = None
        st.session_state["comparison_report"] = None
        st.rerun()

st.markdown("---")

# =============================================================================
# SECTION 2: FIRST SPEAKING ASSESSMENT
# =============================================================================
st.header("🎙️ Section 1: Initial Speaking Assessment")
q1_info = EVALUATION_QUESTIONS["initial"]

with st.container():
    st.subheader("📋 Assessment Question 1")
    st.info(f"""
    ### *"{q1_info['question']}"*
    ⏱️ **Target Duration:** 60–90 seconds | 💡 **Rubric Focus:** Introduction, Relevant Skills, Project Evidence, & Position Fit
    """)

st.markdown("#### Submit Your Spoken Audio Response (Attempt 1)")
tab_mic1, tab_upload1, tab_archive1 = st.tabs([
    "🔴 Live Microphone Recording",
    "📁 Upload WAV Recording",
    "📚 Sample Audio File (For Demonstration)"
])

chosen_audio_path_1 = None
audio_meta_source_1 = ""

with tab_mic1:
    st.markdown("Record your spoken answer using your microphone:")
    mic_audio_1 = st.audio_input("Record Attempt 1", key="mic_1")
    if mic_audio_1 is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(mic_audio_1.read())
            chosen_audio_path_1 = Path(tmp.name)
            audio_meta_source_1 = "live_microphone"
        st.success("✅ Voice recording captured from microphone!")

with tab_upload1:
    uploaded_file_1 = st.file_uploader("Upload audio file (.wav, 16kHz recommended)", type=["wav"], key="upload_1")
    if uploaded_file_1 is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file_1.read())
            chosen_audio_path_1 = Path(tmp.name)
            audio_meta_source_1 = "file_upload"
        st.success(f"✅ Audio file `{uploaded_file_1.name}` uploaded!")

with tab_archive1:
    st.caption("You can select an actual candidate utterance from the project archive for demonstration:")
    spk_dir = config.ARCHIVE_WAVE_DIR
    if spk_dir.exists():
        speakers = sorted([d.name for d in spk_dir.iterdir() if d.is_dir()])[:10]
        if speakers:
            spk_choice = st.selectbox("Select Demo Speaker", speakers, key="spk_choice_1")
            spk_wavs = sorted(list((spk_dir / spk_choice).glob("*.wav")))
            if spk_wavs:
                wav_names = [w.name for w in spk_wavs]
                wav_pick = st.selectbox("Select Utterance", wav_names, key="wav_pick_1")
                archive_wav_path = spk_dir / spk_choice / wav_pick
                if st.button("Use Selected Utterance for Attempt 1", key="btn_archive_1"):
                    chosen_audio_path_1 = archive_wav_path
                    audio_meta_source_1 = f"archive_sample:{wav_pick}"
                    st.success(f"Loaded: `{wav_pick}`")

# Verification & playback before evaluation
if chosen_audio_path_1 and os.path.exists(chosen_audio_path_1):
    st.markdown("#### 🎧 Listen to Submitted Recording Before Evaluation")
    st.audio(str(chosen_audio_path_1))
    
    val1 = engine.validate_audio(str(chosen_audio_path_1), min_duration=5.0, max_duration=180.0)
    if not val1["valid"]:
        st.error(f"❌ Audio Validation Warning: {val1['error']}")
    else:
        st.caption(f"Audio verified: Duration = {val1['duration_sec']:.1f}s | Sample Rate = {val1['sample_rate']} Hz")

    if st.button("🚀 Evaluate Spoken Response (Attempt 1)", type="primary", use_container_width=True, key="eval_btn_1"):
        with st.spinner("Processing speech signal, analyzing acoustic features, running ASR transcription, and scoring..."):
            try:
                eval_res = engine.analyze_recording(str(chosen_audio_path_1))
                weakness = engine.identify_main_weakness(eval_res["scoring"])
                activity = engine.get_single_improvement_activity(weakness["weakness_key"])

                st.session_state["first_eval_result"] = eval_res
                st.session_state["first_audio_meta"] = {
                    "source": audio_meta_source_1,
                    "duration_sec": eval_res["duration_sec"],
                    "timestamp": datetime.now().isoformat()
                }
                st.session_state["first_weakness"] = weakness
                st.session_state["recommended_activity"] = activity

                # Save initial session state to SQLite
                engine.storage.save_session({
                    "session_id": st.session_state["adaptive_session_id"],
                    "student_id": student_id,
                    "status": "initial_assessed",
                    "identified_weakness": weakness["weakness_key"],
                    "weakness_evidence": weakness,
                    "recommended_activity": activity,
                    "first_recording_meta": st.session_state["first_audio_meta"],
                    "first_assessment": eval_res
                })
                st.success("🎉 Attempt 1 successfully evaluated!")
                st.rerun()
            except Exception as e:
                st.error(f"Evaluation error: {str(e)}")

# =============================================================================
# SECTION 3: ASSESSMENT RESULTS (ATTEMPT 1)
# =============================================================================
if st.session_state["first_eval_result"] is not None:
    res1 = st.session_state["first_eval_result"]
    scoring1 = res1["scoring"]
    dims1 = scoring1["dimension_scores"]
    details1 = scoring1["dimension_details"]
    weak1 = st.session_state["first_weakness"]

    st.markdown("---")
    st.header("📊 Section 2: Assessment Results (Attempt 1)")

    # Score Cards
    col_ov, col_fl, col_vo, col_st, col_vd = st.columns(5)
    with col_ov:
        st.metric("🏆 Overall Score", f"{scoring1['overall_score']:.1f} / 100", help="Weighted multi-dimensional score")
        st.caption(f"Tier: **{scoring1['performance_level']}**")
    with col_fl:
        fl_val = dims1.get("fluency")
        st.metric("🗣️ Fluency", f"{fl_val:.1f} / 100" if fl_val is not None else "N/A")
    with col_vo:
        vo_val = dims1.get("vocabulary")
        st.metric("📚 Vocabulary", f"{vo_val:.1f} / 100" if vo_val is not None else "N/A")
    with col_st:
        st_val = dims1.get("answer_structure")
        st.metric("🏗️ Structure", f"{st_val:.1f} / 100" if st_val is not None else "N/A")
    with col_vd:
        vd_val = dims1.get("vocal_delivery")
        st.metric("🔊 Vocal Delivery", f"{vd_val:.1f} / 100" if vd_val is not None else "N/A")

    # Radar/Dimension Chart
    chart_col1, chart_col2 = st.columns([1, 1])
    with chart_col1:
        st.subheader("Dimension Breakdown")
        df_dims = pd.DataFrame([
            {"Dimension": "Fluency", "Score": dims1.get("fluency", 0)},
            {"Dimension": "Vocabulary", "Score": dims1.get("vocabulary", 0) if dims1.get("vocabulary") else 0},
            {"Dimension": "Answer Structure", "Score": dims1.get("answer_structure", 0) if dims1.get("answer_structure") else 0},
            {"Dimension": "Vocal Delivery", "Score": dims1.get("vocal_delivery", 0)}
        ])
        fig_bar = px.bar(df_dims, x="Dimension", y="Score", text="Score", color="Score",
                         color_continuous_scale="Blues", range_y=[0, 100])
        fig_bar.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        st.subheader("Transcription & Acoustic Profile")
        if res1["transcription_success"] and res1["transcript"]:
            st.success(f"**Speech Recognition Transcript ({res1['transcription_source']}):**\n\n> *\"{res1['transcript']}\"*")
        else:
            st.warning(f"Speech transcription notice: {res1.get('transcription_error') or 'Unintelligible speech or ambient noise'}. Acoustic metrics evaluated.")
            
        with st.expander("🔍 View Raw Extracted Metrics", expanded=False):
            st.json({
                "duration_sec": res1["duration_sec"],
                "acoustic_features": res1["acoustic_features"],
                "nlp_features": res1["nlp_features"],
                "structure_rubric": res1["structure_features"]
            })

    # Strengths & Main Weakness Identification
    st.subheader("🎯 Diagnostic Findings")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        # Identify top dimension
        valid_dims = {k: v for k, v in dims1.items() if v is not None}
        best_dim = max(valid_dims, key=valid_dims.get) if valid_dims else "general"
        st.success(f"""
        🌟 **Key Communication Strength:**  
        **{best_dim.replace('_', ' ').title()}** scored highest at **{valid_dims[best_dim]:.1f} / 100**.  
        Continue maintaining this standard during your interview delivery.
        """)

    with d_col2:
        st.error(f"""
        ⚠️ **Primary Identified Weakness:**  
        **{weak1['weakness_name']}** (Score: **{weak1['score']:.1f} / 100**)  
        *{weak1['explanation']}*
        """)
        st.markdown("**Empirical Evidence:**")
        for ev in weak1.get("evidence", []):
            st.markdown(f"- 📌 {ev}")

    # =============================================================================
    # SECTION 4: ONE PERSONALIZED IMPROVEMENT ACTIVITY
    # =============================================================================
    st.markdown("---")
    st.header("💡 Section 3: Personalized Targeted Improvement Activity")
    act = st.session_state["recommended_activity"]

    st.info(f"""
    ### 🏋️ {act['title']}
    ⏱️ **Estimated Practice Time:** ~{act['estimated_time']} | 🎯 **Target Focus:** {act['target_focus']}

    **Why This Activity Was Selected:**  
    {act['why_selected']}

    ---
    **Instructions:**  
    {act['instructions']}
    """)

    st.markdown("👉 *Take 3 to 5 minutes right now to complete this single exercise aloud. Once finished, proceed to Section 4 below to verify your improvement.*")

    # =============================================================================
    # SECTION 5: SECOND SPEAKING ASSESSMENT
    # =============================================================================
    st.markdown("---")
    st.header("🎙️ Section 4: Second Speaking Assessment (Improvement Verification)")
    q2_info = EVALUATION_QUESTIONS["second"]

    st.subheader("📋 Assessment Question 2 (Comparable Difficulty)")
    st.info(f"""
    ### *"{q2_info['question']}"*
    ⏱️ **Target Duration:** 60–90 seconds | 💡 **Rubric Focus:** Concrete strengths, specific past experience, and direct role fit
    """)

    st.caption("Apply what you practised in the improvement activity. Deliver your response using microphone or audio file.")

    tab_mic2, tab_upload2, tab_archive2 = st.tabs([
        "🔴 Live Microphone Recording (Attempt 2)",
        "📁 Upload WAV Recording (Attempt 2)",
        "📚 Sample Audio File (For Demonstration)"
    ])

    chosen_audio_path_2 = None
    audio_meta_source_2 = ""

    with tab_mic2:
        mic_audio_2 = st.audio_input("Record Attempt 2", key="mic_2")
        if mic_audio_2 is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(mic_audio_2.read())
                chosen_audio_path_2 = Path(tmp.name)
                audio_meta_source_2 = "live_microphone_attempt_2"
            st.success("✅ Attempt 2 recording captured from microphone!")

    with tab_upload2:
        uploaded_file_2 = st.file_uploader("Upload audio file (.wav)", type=["wav"], key="upload_2")
        if uploaded_file_2 is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(uploaded_file_2.read())
                chosen_audio_path_2 = Path(tmp.name)
                audio_meta_source_2 = "file_upload_attempt_2"
            st.success(f"✅ Attempt 2 audio file `{uploaded_file_2.name}` uploaded!")

    with tab_archive2:
        spk_dir = config.ARCHIVE_WAVE_DIR
        if spk_dir.exists():
            speakers = sorted([d.name for d in spk_dir.iterdir() if d.is_dir()])[:10]
            if speakers:
                spk_choice_2 = st.selectbox("Select Demo Speaker for Attempt 2", speakers, key="spk_choice_2")
                spk_wavs_2 = sorted(list((spk_dir / spk_choice_2).glob("*.wav")))
                if spk_wavs_2:
                    wav_names_2 = [w.name for w in spk_wavs_2]
                    wav_pick_2 = st.selectbox("Select Utterance for Attempt 2", wav_names_2, key="wav_pick_2")
                    if st.button("Use Selected Utterance for Attempt 2", key="btn_archive_2"):
                        chosen_audio_path_2 = spk_dir / spk_choice_2 / wav_pick_2
                        audio_meta_source_2 = f"archive_sample:{wav_pick_2}"
                        st.success(f"Loaded: `{wav_pick_2}`")

    if chosen_audio_path_2 and os.path.exists(chosen_audio_path_2):
        st.markdown("#### 🎧 Listen to Attempt 2 Recording Before Evaluation")
        st.audio(str(chosen_audio_path_2))
        
        val2 = engine.validate_audio(str(chosen_audio_path_2), min_duration=5.0, max_duration=180.0)
        if not val2["valid"]:
            st.error(f"❌ Audio Validation: {val2['error']}")
        else:
            st.caption(f"Audio verified: Duration = {val2['duration_sec']:.1f}s | Sample Rate = {val2['sample_rate']} Hz")

        if st.button("🚀 Evaluate Spoken Response (Attempt 2) & Generate Comparison", type="primary", use_container_width=True, key="eval_btn_2"):
            with st.spinner("Processing Attempt 2 speech signal, extracting identical dimensions, and synthesizing before-and-after report..."):
                try:
                    eval_res_2 = engine.analyze_recording(str(chosen_audio_path_2))
                    comp_rep = engine.compare_assessments(
                        first_eval=st.session_state["first_eval_result"],
                        second_eval=eval_res_2,
                        targeted_weakness_key=st.session_state["first_weakness"]["weakness_key"]
                    )

                    st.session_state["second_eval_result"] = eval_res_2
                    st.session_state["second_audio_meta"] = {
                        "source": audio_meta_source_2,
                        "duration_sec": eval_res_2["duration_sec"],
                        "timestamp": datetime.now().isoformat()
                    }
                    st.session_state["comparison_report"] = comp_rep

                    # Update persistent SQLite storage
                    engine.storage.save_session({
                        "session_id": st.session_state["adaptive_session_id"],
                        "student_id": student_id,
                        "status": "completed",
                        "identified_weakness": st.session_state["first_weakness"]["weakness_key"],
                        "weakness_evidence": st.session_state["first_weakness"],
                        "recommended_activity": st.session_state["recommended_activity"],
                        "first_recording_meta": st.session_state["first_audio_meta"],
                        "first_assessment": st.session_state["first_eval_result"],
                        "second_recording_meta": st.session_state["second_audio_meta"],
                        "second_assessment": eval_res_2,
                        "comparison_report": comp_rep
                    })
                    st.success("🎉 Attempt 2 evaluated and comparison report generated!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Attempt 2 evaluation error: {str(e)}")

# =============================================================================
# SECTION 6: BEFORE-AND-AFTER COMPARISON REPORT
# =============================================================================
if st.session_state["comparison_report"] is not None:
    rep = st.session_state["comparison_report"]
    res1 = st.session_state["first_eval_result"]
    res2 = st.session_state["second_eval_result"]
    dim_comp = rep["dimension_comparison"]

    st.markdown("---")
    st.header("📈 Section 5: Before-and-After Verification & Progress Report")

    # High level status callout
    status = rep["improvement_status"]
    if status == "Improved":
        st.success(f"### 🏆 Verification Result: {status}\n{rep['summary_statement']}")
    elif status == "Declined":
        st.warning(f"### ⚠️ Verification Result: {status}\n{rep['summary_statement']}")
    else:
        st.info(f"### ℹ️ Verification Result: {status}\n{rep['summary_statement']}")

    # Metrics comparison row
    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    with col_c1:
        st.metric("Initial Overall Score", f"{rep['initial_overall_score']:.1f} / 100")
    with col_c2:
        st.metric("Second Overall Score", f"{rep['second_overall_score']:.1f} / 100",
                  delta=f"{rep['overall_delta']:+.1f} pts")
    with col_c3:
        w_delta = rep["target_weakness_delta"]
        st.metric(f"Targeted: {rep['targeted_weakness'].title()}",
                  f"{dim_comp[rep['targeted_weakness']]['second']:.1f} / 100",
                  delta=f"{w_delta:+.1f} pts" if w_delta is not None else "N/A")
    with col_c4:
        st.metric("Verification Status", status)

    # Plotly Grouped Bar Chart: Before vs After across Dimensions
    categories = []
    initial_scores = []
    second_scores = []

    for dim_name, d_data in dim_comp.items():
        if d_data["initial"] is not None and d_data["second"] is not None:
            categories.append(dim_name.replace('_', ' ').title())
            initial_scores.append(d_data["initial"])
            second_scores.append(d_data["second"])

    fig_comp = go.Figure(data=[
        go.Bar(name='Attempt 1 (Initial)', x=categories, y=initial_scores, marker_color='#90CAF9'),
        go.Bar(name='Attempt 2 (Post-Practice)', x=categories, y=second_scores, marker_color='#1E88E5')
    ])
    fig_comp.update_layout(
        barmode='group',
        title="Comparative Communication Performance: Pre- vs Post-Activity",
        yaxis=dict(title="Score (0-100)", range=[0, 105]),
        xaxis=dict(title="Communication Dimension")
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # Detailed Table of Dimension Changes
    st.subheader("📋 Dimension-Wise Change Breakdown")
    table_rows = []
    for d_k, d_v in dim_comp.items():
        table_rows.append({
            "Dimension": d_k.replace('_', ' ').title(),
            "Attempt 1 Score": f"{d_v['initial']:.1f}" if d_v['initial'] is not None else "Unsupported",
            "Attempt 2 Score": f"{d_v['second']:.1f}" if d_v['second'] is not None else "Unsupported",
            "Change (Delta)": f"{d_v['delta']:+.1f}" if d_v['delta'] is not None else "N/A",
            "Observed Shift": d_v['status'],
            "Targeted Weakness?": "🎯 Yes (Focus Area)" if d_k == rep['targeted_weakness'] else "No"
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, use_container_width=True)

    st.caption(f"ℹ️ **Methodological Context:** {rep['comparability_note']}")
