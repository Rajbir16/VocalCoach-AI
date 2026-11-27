"""
Feature Engineering Pipeline Module (Phase 4)
INT395 University Project

Defines Scikit-Learn compatible transformers and pipelines for acoustic,
demographic, and environmental feature transformations.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from typing import List, Dict, Any

class AcousticFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Constructs domain-justified composite acoustic indicators from raw measurements:
    - snr_proxy: Signal-to-noise ratio proxy (energy / noise_level)
    - clarity_index: Energy attenuated by noise (energy * (1 - noise_level))
    - pitch_energy_ratio: Vocal dynamics index
    - mfcc_spread: Timbral variance coefficient (mfcc_std / mfcc_mean)
    - pace_proxy: Temporal delivery estimate (duration_sec / completeness)
    """

    def __init__(self, eps: float = 1e-5):
        self.eps = eps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        
        # Ensure required columns are present
        energy = X_df["energy"].values.astype(np.float64)
        noise = X_df["noise_level"].values.astype(np.float64)
        pitch = X_df["pitch"].values.astype(np.float64)
        mfcc_mean = X_df["mfcc_mean"].values.astype(np.float64)
        mfcc_std = X_df["mfcc_std"].values.astype(np.float64)
        duration = X_df["duration_sec"].values.astype(np.float64)
        completeness = X_df["completeness"].values.astype(np.float64) if "completeness" in X_df.columns else np.ones_like(duration)
        
        # 1. Signal-to-Noise Ratio proxy
        snr_proxy = energy / (noise + self.eps)
        
        # 2. Vocal clarity index
        clarity_index = energy * np.clip(1.0 - noise, 0.0, 1.0)
        
        # 3. Pitch-energy dynamics
        pitch_energy_ratio = pitch / (energy * 100.0 + self.eps)
        
        # 4. MFCC spectral spread
        mfcc_spread = mfcc_std / (mfcc_mean + self.eps)
        
        # 5. Temporal delivery proxy
        pace_proxy = duration / np.clip(completeness, 0.5, 1.0)
        
        out_df = pd.DataFrame({
            "snr_proxy": snr_proxy,
            "clarity_index": clarity_index,
            "pitch_energy_ratio": pitch_energy_ratio,
            "mfcc_spread": mfcc_spread,
            "pace_proxy": pace_proxy
        }, index=X_df.index)
        
        return out_df

def create_feature_pipeline() -> ColumnTransformer:
    """
    Creates a reproducible Scikit-Learn ColumnTransformer pipeline.
    Standardizes numerical features and one-hot encodes categorical metadata.
    """
    numeric_features = [
        "noise_level", "mfcc_mean", "mfcc_std", "pitch", "energy",
        "duration_sec", "age"
    ]
    categorical_features = ["gender", "device_type", "environment"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), categorical_features)
        ],
        remainder="drop"
    )
    return preprocessor

