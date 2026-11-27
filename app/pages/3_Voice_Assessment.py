"""
Page 3: Voice Assessment (Acoustic, Speech-to-Text & Feedback)
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import pandas as pd
import numpy as np
import tempfile
import os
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
from src.preprocessing.audio_preprocessor import AudioPreprocessor
from src.preprocessing.text_preprocessor import TextPreprocessor
from src.preprocessing.grammar_checker import GrammarChecker
from src.speech.transcriber import SpeechTranscriber
from src.recommendations.recommendation_engine import INTERVIEW_QUESTIONS
from src.models.train_models import FEATURE_COLS
import config

init_session_state()
render_sidebar()

st.title("🎙️ Voice Assessment & Speech-to-Text Feedback")
st.markdown("Record or upload your voice response. The system analyzes your acoustic vocal dynamics, transcribes what you say into text using ASR, checks for filler words, and provides actionable coaching feedback.")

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
        "Standard Acoustic Passage"
    ])

if cat_choice == "Personal Introduction & Background":
    q_list = INTERVIEW_QUESTIONS.get("introduction", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Introduction Prompt", list(q_map.keys()))
    current_q = q_map[selected_label]
    target_dur = current_q["time_limit_sec"]
    structure_hint = current_q["expected_structure"]
elif cat_choice == "Behavioral (STAR Method)":
    q_list = INTERVIEW_QUESTIONS.get("behavioral", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Behavioral Question", list(q_map.keys()))
    current_q = q_map[selected_label]
    target_dur = current_q["time_limit_sec"]
    structure_hint = "STAR: Situation, Task, Action, Result"
elif cat_choice == "Technical Communication":
    q_list = INTERVIEW_QUESTIONS.get("technical", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Technical Question", list(q_map.keys()))
    current_q = q_map[selected_label]
    target_dur = current_q["time_limit_sec"]
    structure_hint = "Clear explanation of technical concepts and problem-solving process"
elif cat_choice == "Situational Judgment":
    q_list = INTERVIEW_QUESTIONS.get("situational", [])
    q_map = {f"[{q['id']}] {q['question']}": q for q in q_list}
    selected_label = st.selectbox("Select Situational Question", list(q_map.keys()))
    current_q = q_map[selected_label]
    target_dur = current_q["time_limit_sec"]
    structure_hint = "Structured reasoning, trade-offs, and clear resolution"
else:
    current_q = {
        "id": "PASSAGE_01",
        "question": ("When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow. "
            "The rainbow is a division of white light into many beautiful colors. These take the shape "
            "of a long round arch, with its path high above, and its two ends apparently beyond the horizon."),
        "category": "Acoustic Rainbow Passage",
        "time_limit_sec": 30
    }
    target_dur = 30
    structure_hint = "Standardized phonetic passage to measure articulation and vocal stability"

# Render Question Card
with st.container():
    st.info(f"""
    **Question Prompt:**  
    ### *"{current_q['question']}"*  
    ⏱️ **Recommended Duration:** ~{target_dur} seconds | 💡 **Target Rubric:** {structure_hint}
    """)

st.markdown("---")

# ---------------------------------------------------------
# SECTION 2: AUDIO INPUT (LIVE RECORDING / UPLOAD / DATASET)
# ---------------------------------------------------------
st.subheader("🎙️ Step 2: Provide Your Spoken Audio Response")

input_mode = st.radio("Choose Audio Source",
    [
        "🔴 Record Voice Live (Microphone)",
        "📁 Upload Audio File (.wav)",
        "📚 Select Dataset Audio Sample (Kaggle Dataset)"
    ],
    horizontal=True)

selected_file_path = None

if input_mode == "🔴 Record Voice Live (Microphone)":
    st.markdown("Click the **Microphone** button below to record your response directly in your browser:")
    recorded_audio = st.audio_input("Record your answer")
    
    if recorded_audio is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(recorded_audio.read())
            selected_file_path = Path(tmp.name)
        st.success("✅ Voice recording captured successfully!")

elif input_mode == "📁 Upload Audio File (.wav)":
    uploaded = st.file_uploader("Upload candidate audio file (.wav format, 16 kHz recommended)", type=["wav"])
    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded.read())
            selected_file_path = Path(tmp.name)
        st.success("✅ Audio file uploaded successfully!")

else:
    # Dataset Sample
    test_df = pd.read_csv(config.PROCESSED_DATA_DIR / "test.csv")
    speakers = sorted(test_df["speaker_id"].unique())
    selected_speaker = st.selectbox("Select Test Set Speaker", speakers)
    
    spk_wav_dir = config.ARCHIVE_WAVE_DIR / selected_speaker
    if spk_wav_dir.exists():
        wav_files = sorted(list(spk_wav_dir.glob("*.wav")))
        if wav_files:
            file_names = [f.name for f in wav_files]
            chosen_name = st.selectbox("Select Audio Utterance", file_names)
            selected_file_path = spk_wav_dir / chosen_name
            st.info(f"Loaded: `{selected_file_path.name}` from speaker `{selected_speaker}`")
        else:
            st.warning(f"No WAV files found in {spk_wav_dir}")
    else:
        st.warning("Archive WAVE directory not found. Please use the live recorder or file upload.")

# ---------------------------------------------------------
# SECTION 3: AUDIO ANALYSIS, ASR & FEEDBACK
# ---------------------------------------------------------
if selected_file_path and os.path.exists(selected_file_path):
    st.markdown("---")
    st.subheader("🎧 Step 3: Listen & Analyze")
    st.audio(str(selected_file_path))
    
    if st.button("🚀 Analyze Audio & Generate Multi-Modal Feedback", type="primary", use_container_width=True):
        with st.spinner("Analyzing acoustic features, transcribing voice to text, and computing feedback..."):
            try:
                # 1. Load and extract raw acoustic DSP features
                y, sr, duration = preprocessor.load_and_validate(str(selected_file_path))
                dsp_feats = preprocessor.extract_features(y, sr)
                
                # Extract foundational values
                rms_energy = dsp_feats["rms_energy"]
                silence_ratio = dsp_feats["silence_ratio"]
                noise_level = float(np.clip(silence_ratio * 0.8 + 0.1, 0.05, 0.95))
                energy = float(np.clip(rms_energy * 8.0, 0.1, 0.95))
                pitch = float(dsp_feats["estimated_pitch_hz"] if dsp_feats["estimated_pitch_hz"] > 0 else 180.0)
                mfcc_mean = float(np.clip(dsp_feats["spectral_centroid_hz"] / 500.0, 1.0, 10.0))
                mfcc_std = float(mfcc_mean * 0.25)
                completeness = float(np.clip(dsp_feats["speaking_duration"] / max(duration, 0.1), 0.3, 1.0))
                
                # 2. Build feature vector
                sample_dict = {
                    "noise_level": noise_level,
                    "energy": energy,
                    "pitch": pitch,
                    "mfcc_mean": mfcc_mean,
                    "mfcc_std": mfcc_std,
                    "duration_sec": duration,
                    "completeness": completeness,
                    "snr_proxy": energy / (noise_level + 1e-5),
                    "clarity_index": energy * (1.0 - noise_level),
                    "pitch_energy_ratio": pitch / (energy * 100.0 + 1e-5),
                    "mfcc_spread": mfcc_std / (mfcc_mean + 1e-5),
                    "pace_proxy": duration / max(completeness, 0.5),
                    "age": 22.0,
                    "gender_M": 1.0,
                    "device_mobile": 1.0,
                    "env_home": 1.0,
                    "env_lab": 0.0,
                    "env_outdoor": 0.0
                }
                
                feat_df = pd.DataFrame([sample_dict])[FEATURE_COLS]
                
                # 3. Model Prediction
                pred_score = float(reg_model.predict(feat_df)[0])
                pred_fluency = int(cls_model.predict(feat_df)[0])
                
                # 4. Automated Speech-to-Text Transcription (ASR)
                asr_result = transcriber.transcribe(str(selected_file_path))
                raw_transcript = asr_result["transcript"] if asr_result["success"] else ""
                
                # Run NLP & Grammarly-style grammar inspection on transcribed speech
                nlp_feats = None
                grammar_res = None
                if raw_transcript:
                    nlp_feats = text_preprocessor.extract_features(raw_transcript, duration_sec=duration)
                    grammar_res = grammar_checker.check_grammar(raw_transcript)
                    
                    sample_dict["filler_word_ratio"] = nlp_feats["filler_word_ratio"]
                    sample_dict["vocabulary_diversity"] = nlp_feats["vocabulary_diversity"]
                    sample_dict["star_score"] = nlp_feats["star_score"]
                    sample_dict["speaking_pace_wpm"] = nlp_feats["speaking_pace_wpm"]
                    
                    st.session_state["latest_nlp_features"] = nlp_feats
                    st.session_state["latest_grammar_score"] = grammar_res["grammar_score"]
                else:
                    st.session_state["latest_grammar_score"] = None
                
                # 5. Generate Multi-Modal Recommendations
                rec_report = engine.generate_recommendations(
                    sample_dict,
                    predicted_score=pred_score,
                    question=current_q.get("question", ""),
                    response_text=raw_transcript if raw_transcript else "Voice response recorded (audio only)",
                    session_type="Voice Assessment",
                    grammar_score=grammar_res["grammar_score"] if grammar_res else None
                )
                
                # Save to session (NO sub-score data displayed)
                st.session_state["latest_audio_features"] = sample_dict
                st.session_state["latest_predicted_score"] = pred_score
                st.session_state["latest_recommendation_report"] = rec_report
                
                # Automatically record progress
                engine.save_student_progress(st.session_state["current_student_id"], rec_report)
                
                st.success("🎉 Voice & Speech Analysis Complete!")
                
                # Summary Score Cards (NO accuracy, fluency band, or prosodic displayed)
                res_col1, res_col2, res_col3, res_col4 = st.columns(4)
                with res_col1:
                    st.metric("Communication Proficiency", f"{pred_score:.2f} / 10.0")
                with res_col2:
                    g_score_disp = f"{grammar_res['grammar_score']}% Clean" if grammar_res else "Audio Processed"
                    st.metric("Grammar & Phrasing", g_score_disp)
                with res_col3:
                    clarity_pct = int(min(1.0, sample_dict['clarity_index'] / 0.6) * 100)
                    st.metric("Vocal Clarity", f"{clarity_pct}%")
                with res_col4:
                    st.metric("Speaking Duration", f"{duration:.1f}s")
                    
                st.markdown("---")
                
                # ---------------------------------------------------------
                # SPEECH-TO-TEXT TRANSCRIPT & GRAMMAR MISTAKE FEEDBACK
                # ---------------------------------------------------------
                st.subheader("📝 Transcribed Speech & Grammar Inspection")
                
                if asr_result["success"] and raw_transcript:
                    st.info(f"**Transcribed Speech [ASR-Generated]:**\n\n> *\"{raw_transcript}\"*")
                    
                    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
                    with t_col1:
                        st.metric("Words Spoken", nlp_feats["word_count"])
                    with t_col2:
                        st.metric("Speaking Pace", f"{nlp_feats['speaking_pace_wpm']:.1f} WPM" if nlp_feats.get('speaking_pace_wpm') else "N/A")
                    with t_col3:
                        st.metric("Filler Words", nlp_feats["filler_word_count"])
                    with t_col4:
                        st.metric("Vocabulary Diversity", f"{nlp_feats['vocabulary_diversity']:.2f}")
                        
                    # Grammarly-style grammar errors and suggestions card
                    st.markdown("#### 🔍 Grammar, Spelling & Style Feedback (Grammarly-Style)")
                    if grammar_res and grammar_res["issues"]:
                        st.warning(f"⚠️ **{len(grammar_res['issues'])} Grammar & Phrasing Opportunities Identified:**")
                        for idx, issue in enumerate(grammar_res["issues"], 1):
                            sev_badge = "🔴 High" if issue["severity"] == "high" else ("🟡 Medium" if issue["severity"] == "medium" else "🔵 Polish")
                            with st.container():
                                st.markdown(f"**{idx}. [{issue['category']}] ({sev_badge})**")
                                st.markdown(f"- **Detected:** `{issue['detected']}`")
                                st.markdown(f"- **Suggested Correction:** `{issue['suggestion']}`")
                                st.markdown(f"- *Rule / Explanation:* {issue['explanation']}")
                                
                        if grammar_res.get("corrected_text") and grammar_res["corrected_text"] != raw_transcript:
                            st.markdown("##### ✨ Polished Transcript (Corrected Phrasing):")
                            st.success(f"> *\"{grammar_res['corrected_text']}\"*")
                    else:
                        st.success("🎉 **Flawless Grammar & Phrasing!** No grammatical errors, agreement mismatches, or duplicate words detected.")
                        
                    if nlp_feats["detected_fillers"]:
                        st.warning(f"⚠️ **Detected Fillers in Audio:** {nlp_feats['detected_fillers']}")
                    else:
                        st.success("🎉 **Zero Filler Words Detected!** Confident, fluid delivery.")
                else:
                    st.warning(f"Voice captured and evaluated acoustically. (ASR Note: {asr_result.get('error', 'Audio transcription service was offline or speech was inaudible.')})")
                    st.caption("You can also visit **Page 4: Text Assessment** to analyze transcripts with full manual editing and grammar inspection.")
                    
                st.markdown("---")
                
                # ---------------------------------------------------------
                # COACHING FEEDBACK & ACTIONABLE PRESCRIPTIONS
                # ---------------------------------------------------------
                st.subheader("💡 Genuine Coaching Feedback & Improvement Plan")
                
                st.info(f"**Diagnostic Summary:** {rec_report['overall_assessment']}")
                
                if rec_report.get("strengths"):
                    st.markdown("**🌟 Recognized Strengths:**")
                    for s in rec_report["strengths"]:
                        st.success(f"✔️ {s}")
                        
                st.markdown("**🛠️ Actionable Improvement Drills:**")
                for rec in rec_report.get("recommendations", []):
                    sev = rec.get("severity", "medium").upper()
                    with st.expander(f"[{sev}] {rec.get('category')}: {rec.get('finding')}", expanded=(sev == "HIGH")):
                        for step in rec.get("advice", []):
                            st.write(f"- {step}")
                        st.markdown(f"**Target Exercise:** *{rec.get('exercise')}*")
                        
            except Exception as e:
                st.error(f"Error during audio processing: {e}")
