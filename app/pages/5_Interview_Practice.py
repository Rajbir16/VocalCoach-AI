"""
Page 5: Interview Practice Simulator (Voice & Text Modes)
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import tempfile
import os
import pandas as pd
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = PROJECT_ROOT / "app"
for p in [str(PROJECT_ROOT), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.components.ui_utils import init_session_state, render_sidebar, load_models, get_recommendation_engine, render_previous_session_card
except ModuleNotFoundError:
    from components.ui_utils import init_session_state, render_sidebar, load_models, get_recommendation_engine, render_previous_session_card
from src.recommendations.recommendation_engine import INTERVIEW_QUESTIONS
from src.preprocessing.text_preprocessor import TextPreprocessor
from src.preprocessing.grammar_checker import GrammarChecker
from src.preprocessing.audio_preprocessor import AudioPreprocessor
from src.speech.transcriber import SpeechTranscriber
from src.models.train_models import FEATURE_COLS
import config

init_session_state()
render_sidebar()

st.title("🎯 Interview Practice Simulator")
st.markdown("Practice answering realistic interview questions with real-time rubric feedback, live voice recording, and AI evaluation.")

# Display previous session record when opening page before submitting a new one
curr_student_id = st.session_state.get("current_student_id", "STU_DEMO_01")
render_previous_session_card(curr_student_id)
st.markdown("---")

reg_model, cls_model = load_models()
preprocessor = AudioPreprocessor(target_sr=16000)
text_preprocessor = TextPreprocessor()
grammar_checker = GrammarChecker()
transcriber = SpeechTranscriber()
engine = get_recommendation_engine()

# -------------------------------------------------------------
# STEP 1: QUESTION SELECTION
# -------------------------------------------------------------
st.subheader("📋 Step 1: Select Interview Question")

category = st.selectbox(
    "Select Interview Question Domain",
    ["Introduction", "Behavioral", "Technical", "Situational"]
)
cat_key = category.lower()

questions = INTERVIEW_QUESTIONS.get(cat_key, [])
question_map = {f"[{q['id']}] {q['question']}": q for q in questions}

selected_q_text = st.selectbox("Select Question", list(question_map.keys()))
active_q = question_map[selected_q_text]

st.info(f"""
**Active Question:**  
### *"{active_q['question']}"*  
⏱️ **Time Limit:** {active_q['time_limit_sec']} seconds | 💡 **Rubric Structure:** {active_q['expected_structure'].upper()}
""")

st.markdown("---")

# -------------------------------------------------------------
# STEP 2: ANSWER DELIVERY MODE (VOICE OR TEXT)
# -------------------------------------------------------------
st.subheader("🎙️ Step 2: Deliver Your Answer")

practice_mode = st.radio(
    "Choose Response Mode",
    [
        "🔴 Live Voice Speaking Mode (Record with Microphone)",
        "✍️ Written Text Entry Mode"
    ],
    horizontal=True
)

user_answer = ""
recorded_file_path = None
duration_seconds = active_q["time_limit_sec"]

if practice_mode == "🔴 Live Voice Speaking Mode (Record with Microphone)":
    st.markdown("Click the **Microphone** button below to speak your answer aloud:")
    recorded_audio = st.audio_input("Record your interview answer")
    
    if recorded_audio is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(recorded_audio.read())
            recorded_file_path = Path(tmp.name)
        st.success("✅ Voice recording captured! You can listen back below or click Evaluate:")
        st.audio(str(recorded_file_path))
        
        # Auto-transcribe spoken voice to text preview
        with st.spinner("Transcribing your spoken answer to text..."):
            asr_res = transcriber.transcribe(str(recorded_file_path))
            if asr_res["success"] and asr_res["transcript"]:
                user_answer = asr_res["transcript"]
                st.info(f"**Transcribed Speech [ASR]:**\n\n> *\"{user_answer}\"*")
            else:
                st.caption(f"ASR Note: {asr_res.get('error', 'Microphone audio captured. Ready for acoustic evaluation.')}")

else:
    # Text mode
    sample_text_placeholder = "Describe your situation, task, actions, and results clearly..."
    user_answer = st.text_area("Your Response:", placeholder=sample_text_placeholder, height=160)

st.markdown("---")

# -------------------------------------------------------------
# STEP 3: SUBMIT & EVALUATE
# -------------------------------------------------------------
if st.button("🚀 Evaluate Interview Response", type="primary", use_container_width=True):
    # Check if input is provided
    if practice_mode == "🔴 Live Voice Speaking Mode (Record with Microphone)" and not recorded_file_path:
        st.warning("Please record your voice response first using the microphone button.")
    elif practice_mode == "✍️ Written Text Entry Mode" and not user_answer.strip():
        st.warning("Please enter your written answer before submitting.")
    else:
        with st.spinner("Evaluating your response against rubric standards..."):
            pred_score = None
            pred_fluency = None
            sample_dict = None
            
            # 1. Voice acoustic analysis if voice was recorded
            if recorded_file_path and os.path.exists(recorded_file_path):
                try:
                    y, sr, dur = preprocessor.load_and_validate(str(recorded_file_path))
                    duration_seconds = dur
                    dsp = preprocessor.extract_features(y, sr)
                    
                    rms = dsp["rms_energy"]
                    silence = dsp["silence_ratio"]
                    noise = float(np.clip(silence * 0.8 + 0.1, 0.05, 0.95))
                    energy = float(np.clip(rms * 8.0, 0.1, 0.95))
                    pitch = float(dsp["estimated_pitch_hz"] if dsp["estimated_pitch_hz"] > 0 else 180.0)
                    mfcc_m = float(np.clip(dsp["spectral_centroid_hz"] / 500.0, 1.0, 10.0))
                    mfcc_s = float(mfcc_m * 0.25)
                    comp = float(np.clip(dsp["speaking_duration"] / max(dur, 0.1), 0.3, 1.0))
                    
                    sample_dict = {
                        "noise_level": noise,
                        "energy": energy,
                        "pitch": pitch,
                        "mfcc_mean": mfcc_m,
                        "mfcc_std": mfcc_s,
                        "duration_sec": dur,
                        "completeness": comp,
                        "snr_proxy": energy / (noise + 1e-5),
                        "clarity_index": energy * (1.0 - noise),
                        "pitch_energy_ratio": pitch / (energy * 100.0 + 1e-5),
                        "mfcc_spread": mfcc_s / (mfcc_m + 1e-5),
                        "pace_proxy": dur / max(comp, 0.5),
                        "age": 22.0,
                        "gender_M": 1.0,
                        "device_mobile": 1.0,
                        "env_home": 1.0,
                        "env_lab": 0.0,
                        "env_outdoor": 0.0
                    }
                    
                    feat_df = pd.DataFrame([sample_dict])[FEATURE_COLS]
                    if reg_model is not None:
                        pred_score = float(reg_model.predict(feat_df)[0])
                    if cls_model is not None:
                        pred_fluency = int(cls_model.predict(feat_df)[0])
                        
                    st.session_state["latest_audio_features"] = sample_dict
                    st.session_state["latest_predicted_score"] = pred_score
                except Exception as e:
                    st.warning(f"Acoustic extraction notice: {e}")

            # 2. Linguistic, grammar and rubric evaluation
            eval_text = user_answer.strip() if user_answer.strip() else "Spoken answer recorded."
            nlp_res = text_preprocessor.extract_features(eval_text, duration_sec=duration_seconds)
            grammar_res = grammar_checker.check_grammar(eval_text)
            
            st.session_state["latest_nlp_features"] = nlp_res
            st.session_state["latest_grammar_score"] = grammar_res["grammar_score"]
            
            # 3. Recommendations
            rec_features = sample_dict if sample_dict else {
                "clarity_index": 0.55,
                "energy": 0.60,
                "noise_level": 0.20,
                "duration_sec": duration_seconds
            }
            rec_features["filler_word_ratio"] = nlp_res["filler_word_ratio"]
            rec_features["vocabulary_diversity"] = nlp_res["vocabulary_diversity"]
            rec_features["star_score"] = nlp_res["star_score"]
            rec_features["speaking_pace_wpm"] = nlp_res["speaking_pace_wpm"]
            
            # If no acoustic score was computed (e.g. text mode), compute rubric delivery score
            if pred_score is None:
                pred_score = round(
                    min(10.0, max(1.0, 
                        (grammar_res["grammar_score"] / 10.0) * 0.40 + 
                        (nlp_res["vocabulary_diversity"] * 10.0) * 0.25 + 
                        (nlp_res["star_score"] * 10.0) * 0.25 + 
                        max(0.0, 1.0 - nlp_res["filler_word_ratio"] * 5.0) * 1.0
                    )), 2
                )
                st.session_state["latest_predicted_score"] = pred_score

            rec_report = engine.generate_recommendations(
                rec_features,
                predicted_score=pred_score,
                question=active_q.get("question", ""),
                response_text=eval_text,
                session_type=f"Interview Practice ({category})",
                grammar_score=grammar_res["grammar_score"]
            )
            st.session_state["latest_recommendation_report"] = rec_report
            engine.save_student_progress(st.session_state["current_student_id"], rec_report)
            
            st.success("🎉 Practice Response Evaluated Successfully!")
            
            # Metrics Row (NO accuracy, fluency band, or prosodic displayed)
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric("Delivery Score", f"{pred_score:.2f} / 10.0" if pred_score else "Rubric Scored")
            with m_col2:
                st.metric("Grammar & Phrasing", f"{grammar_res['grammar_score']}% Clean")
            with m_col3:
                st.metric("Total Words", nlp_res["word_count"])
            with m_col4:
                st.metric("Speaking Cadence", f"{nlp_res['speaking_pace_wpm']:.1f} WPM" if nlp_res.get('speaking_pace_wpm') else "N/A")

            st.markdown("---")
            
            # Grammarly-style grammar errors section
            st.subheader("🔍 Grammar, Spelling & Style Feedback (Grammarly-Style)")
            st.info(f"**Grammar Polish Summary:** {grammar_res['feedback_summary']}")
            if grammar_res["issues"]:
                for idx, issue in enumerate(grammar_res["issues"][:4], 1):
                    with st.expander(f"{idx}. [{issue['category']}] Issue: '{issue['detected']}'", expanded=False):
                        st.markdown(f"- **Detected:** `{issue['detected']}`")
                        st.markdown(f"- **Suggested Fix:** `{issue['suggestion']}`")
                        st.markdown(f"- **Explanation:** {issue['explanation']}")
                if grammar_res.get("corrected_text") and grammar_res["corrected_text"] != eval_text:
                    st.markdown("##### ✨ Polished Answer Preview:")
                    st.success(f"> *\"{grammar_res['corrected_text']}\"*")
            else:
                st.success("🎉 **Flawless Grammar & Phrasing!** No grammatical issues found.")
                
            st.markdown("---")
            
            col_left, col_right = st.columns(2)
            
            with col_left:
                st.subheader("🎯 Rubric & Structure Breakdown")
                if cat_key == "behavioral":
                    for part, status in nlp_res["star_components"].items():
                        if status:
                            st.success(f"✅ **{part.capitalize()}**: Clear evidence found in your response.")
                        else:
                            st.warning(f"⚠️ **{part.capitalize()}**: Missing. Explicitly mention the {part} of this experience.")
                elif cat_key == "introduction":
                    st.info("**Introduction Formula Check (Present-Past-Future):**")
                    st.write("- **Present**: State your current academic/professional standing.")
                    st.write("- **Past**: Highlight 2–3 key technical achievements or projects.")
                    st.write("- **Future**: Connect your aspirations directly to this target position.")
                else:
                    st.write(f"Evaluated against: **{active_q['expected_structure'].upper()}**")
                    if nlp_res["word_count"] >= 40:
                        st.success("✅ Good depth and elaboration provided.")
                    else:
                        st.warning("⚠️ Response is brief. Provide more technical context and detail.")
                        
            with col_right:
                st.subheader("💬 Fluency & Coaching Feedback")
                if nlp_res["filler_word_count"] > 0:
                    st.warning(f"⚠️ **{nlp_res['filler_word_count']} Filler Words Detected:** {nlp_res['detected_fillers']}")
                else:
                    st.success("🎉 Zero filler words detected! Strong, confident delivery.")
                    
                st.markdown("**Actionable Feedback:**")
                for rec in rec_report.get("recommendations", [])[:2]:
                    st.write(f"- **{rec.get('category')}**: {rec.get('finding')}")
                    st.caption(f"Drill: {rec.get('exercise')}")
