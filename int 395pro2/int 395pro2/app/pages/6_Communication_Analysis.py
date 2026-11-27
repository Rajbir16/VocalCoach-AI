"""
Page 6: In-Depth Communication Analysis
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = PROJECT_ROOT / "app"
for p in [str(PROJECT_ROOT), str(APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from app.components.ui_utils import init_session_state, render_sidebar
except ModuleNotFoundError:
    from components.ui_utils import init_session_state, render_sidebar

init_session_state()
render_sidebar()

st.title("🔬 Deep Communication & Acoustic Breakdown")
st.markdown("Multi-dimensional analysis of vocal dynamics, clarity, delivery speed, and acoustic signal characteristics.")

DEFAULT_AUDIO_FEAT = {
    "clarity_index": 0.58,
    "energy": 0.72,
    "noise_level": 0.18,
    "pitch": 185.0,
    "completeness": 0.92,
    "snr_proxy": 4.0,
    "pace_proxy": 4.2
}

DEFAULT_NLP_FEAT = {
    "vocabulary_diversity": 0.65,
    "filler_word_ratio": 0.02,
    "star_score": 0.75,
    "speaking_pace_wpm": 140
}

raw_audio_feat = st.session_state.get("latest_audio_features")
raw_nlp_feat = st.session_state.get("latest_nlp_features")

if not raw_audio_feat and not raw_nlp_feat:
    st.info("ℹ️ No active assessment data in memory. Displaying reference benchmarks from a high-proficiency speaker.")
    audio_feat = DEFAULT_AUDIO_FEAT
    nlp_feat = DEFAULT_NLP_FEAT
else:
    if not raw_audio_feat:
        st.info("ℹ️ No voice assessment in this session yet. Showing reference baseline for acoustic metrics.")
        audio_feat = DEFAULT_AUDIO_FEAT
    else:
        audio_feat = raw_audio_feat

    if not raw_nlp_feat:
        st.info("ℹ️ No text response analyzed in this session yet. Showing reference baseline for linguistic metrics.")
        nlp_feat = DEFAULT_NLP_FEAT
    else:
        nlp_feat = raw_nlp_feat

c_left, c_right = st.columns(2)

with c_left:
    st.subheader("🕸️ Communication Radar Chart")
    
    categories = ['Clarity', 'Energy / Volume', 'Environment Quietness', 'Structure (STAR)', 'Vocabulary Diversity']
    
    # Normalize values safely for radar
    clarity_val = audio_feat.get("clarity_index", 0.5) if isinstance(audio_feat, dict) else 0.5
    energy_val = audio_feat.get("energy", 0.5) if isinstance(audio_feat, dict) else 0.5
    noise_val = audio_feat.get("noise_level", 0.2) if isinstance(audio_feat, dict) else 0.2
    star_val = nlp_feat.get("star_score", 0.5) if isinstance(nlp_feat, dict) else 0.5
    vocab_val = nlp_feat.get("vocabulary_diversity", 0.5) if isinstance(nlp_feat, dict) else 0.5
    
    clarity_norm = min(1.0, max(0.0, clarity_val / 0.7))
    energy_norm = min(1.0, max(0.0, energy_val / 0.8))
    env_norm = min(1.0, max(0.0, 1.0 - noise_val))
    star_norm = min(1.0, max(0.0, star_val))
    vocab_norm = min(1.0, max(0.0, vocab_val / 0.7))
    
    values = [clarity_norm, energy_norm, env_norm, star_norm, vocab_norm]
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Candidate Assessment',
        line=dict(color='#2E86AB')))
    
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        height=380,
        margin=dict(l=40, r=40, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

with c_right:
    st.subheader("📊 Key Feature Indicators")
    
    clarity_disp = audio_feat.get("clarity_index", 0) if isinstance(audio_feat, dict) else 0
    energy_disp = audio_feat.get("energy", 0) if isinstance(audio_feat, dict) else 0
    noise_disp = audio_feat.get("noise_level", 0) if isinstance(audio_feat, dict) else 0
    pitch_disp = audio_feat.get("pitch", 0) if isinstance(audio_feat, dict) else 0
    filler_disp = (nlp_feat.get("filler_word_ratio", 0) * 100) if isinstance(nlp_feat, dict) else 0
    
    feat_df = pd.DataFrame([
        {"Feature": "Clarity Index", "Measured Value": f"{clarity_disp:.3f}", "Benchmark": "≥ 0.45", "Status": "Optimal" if clarity_disp >= 0.45 else "Needs Work"},
        {"Feature": "RMS Energy", "Measured Value": f"{energy_disp:.3f}", "Benchmark": "≥ 0.40", "Status": "Optimal" if energy_disp >= 0.40 else "Needs Work"},
        {"Feature": "Noise Interference", "Measured Value": f"{noise_disp:.3f}", "Benchmark": "≤ 0.25", "Status": "Optimal" if noise_disp <= 0.25 else "Noisy"},
        {"Feature": "Pitch (F0)", "Measured Value": f"{pitch_disp:.1f} Hz", "Benchmark": "100–300 Hz", "Status": "Natural"},
        {"Feature": "Filler Word Ratio", "Measured Value": f"{filler_disp:.1f}%", "Benchmark": "≤ 4.0%", "Status": "Optimal" if filler_disp <= 4.0 else "Needs Work"}
    ])
    st.dataframe(feat_df, hide_index=True, use_container_width=True)
    
    st.info("💡 **Scientific Note**: Pitch and energy measures represent physical acoustic waveforms and DSP estimates. They reflect audio transmission characteristics and speaking cadence rather than internal psychological traits.")
