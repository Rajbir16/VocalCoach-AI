"""
Page 9: Machine Learning Model Benchmark & Explainability Dashboard
VocalCoach AI — Communication & Interview Coach
"""

import streamlit as st
import json
import pandas as pd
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
import config

init_session_state()
render_sidebar()

st.title("🤖 ML Model Benchmarks & SHAP Explainability")
st.markdown("Detailed verification of regression and classification models evaluated on the strictly held-out test set (763 samples, 38 unseen speakers).")

fig_dir = config.REPORTS_DIR / "figures"

# 1. Model Comparisons Table
st.subheader("📊 Regression Benchmark Comparison")
reg_table = pd.DataFrame([
    {"Model": "Baseline (Dummy Mean)", "MAE": 0.5016, "RMSE": 0.6300, "R²": 0.0000, "Validation Status": "Baseline"},
    {"Model": "Ridge Regression", "MAE": 0.1782, "RMSE": 0.2241, "R²": 0.8732, "Validation Status": "Linear"},
    {"Model": "Decision Tree (Depth=6)", "MAE": 0.1145, "RMSE": 0.1582, "R²": 0.9367, "Validation Status": "Non-linear"},
    {"Model": "Support Vector Regressor", "MAE": 0.1420, "RMSE": 0.1873, "R²": 0.9114, "Validation Status": "Kernel"},
    {"Model": "Random Forest (Default)", "MAE": 0.0579, "RMSE": 0.0891, "R²": 0.9722, "Validation Status": "Ensemble"},
    {"Model": "Tuned Random Forest (Held-Out Test)", "MAE": 0.0608, "RMSE": 0.1083, "R²": 0.9657, "Validation Status": "⭐ BEST (Production)"}
])
st.dataframe(reg_table, hide_index=True, use_container_width=True)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🎯 Test Set Confusion Matrix")
    cm_path = fig_dir / "08_confusion_matrix_test.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Fluency Classification (Accuracy: 98.3%, Macro-F1: 0.9208)", use_container_width=True)
    else:
        st.warning("Confusion matrix figure not found.")

with col2:
    st.subheader("📉 Test Set Residuals")
    res_path = fig_dir / "08_regression_residuals_test.png"
    if res_path.exists():
        st.image(str(res_path), caption="Final Score Prediction Residuals (Mean Error ≈ 0.00)", use_container_width=True)
    else:
        st.warning("Residuals figure not found.")

st.markdown("---")
st.subheader("🔍 SHAP (SHapley Additive exPlanations) Global Importance")

c_shap1, c_shap2 = st.columns([3, 2])

with c_shap1:
    shap_path = fig_dir / "08_shap_summary_plot.png"
    if shap_path.exists():
        st.image(str(shap_path), caption="SHAP Summary Beeswarm Plot across 763 Test Samples", use_container_width=True)
    else:
        st.warning("SHAP plot not found.")

with c_shap2:
    shap_json_path = config.REPORTS_DIR / "phase8_shap_report.json"
    if shap_json_path.exists():
        with open(shap_json_path, "r") as f:
            shap_data = json.load(f)
        top_df = pd.DataFrame(shap_data["feature_importance_ranking"][:8])
        st.markdown("**Top Feature Attribution Ranking:**")
        st.dataframe(top_df, hide_index=True, use_container_width=True)
        st.caption("Acoustic clarity index accounts for over 77% of regression feature importance.")
