"""
Audio Preprocessing and Acoustic Feature Extraction Module
INT395 University Project

Provides DSP functions for speech processing using soundfile, scipy, and numpy.
"""

import os
import soundfile as sf
import numpy as np
import scipy.signal as signal
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

class AudioPreprocessor:
    """Preprocesses audio waveforms and extracts acoustic speech features."""

    def __init__(self, target_sr: int = 16000):
        self.target_sr = target_sr

    def load_and_validate(self, file_path: str) -> Tuple[np.ndarray, int, float]:
        """
        Loads an audio file and validates its integrity.
        Returns: (audio_signal, sample_rate, duration_sec)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
            
        try:
            data, sr = sf.read(file_path)
        except Exception as e:
            raise ValueError(f"Corrupted or unsupported audio file '{file_path}': {e}")
            
        if len(data) == 0:
            raise ValueError(f"Audio file '{file_path}' contains zero samples.")
            
        # If stereo, convert to mono by averaging channels
        if len(data.shape) > 1 and data.shape[1] > 1:
            data = np.mean(data, axis=1)
            
        # Ensure float32 representation
        data = data.astype(np.float32)
        duration = float(len(data)) / float(sr)
        
        return data, sr, duration

    def extract_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """
        Extracts foundational acoustic features:
        - duration_sec
        - rms_energy
        - zero_crossing_rate
        - silence_ratio
        - active_speaking_duration
        - estimated_pitch_hz
        - spectral_centroid_hz
        """
        duration = float(len(y)) / float(sr)
        
        # 1. Root-Mean-Square (RMS) Energy
        rms = float(np.sqrt(np.mean(y ** 2)))
        
        # 2. Zero Crossing Rate (ZCR)
        zcr = float(np.mean(np.abs(np.diff(np.sign(y)))) / 2.0) if len(y) > 1 else 0.0
        
        # 3. Short-Time Energy & Silence Ratio
        frame_len = int(0.025 * sr)  # 25 ms frame
        hop_len = int(0.010 * sr)    # 10 ms hop
        
        if len(y) >= frame_len:
            frames = [y[i:i + frame_len] for i in range(0, len(y) - frame_len, hop_len)]
            frame_energies = np.array([np.sum(f ** 2) for f in frames])
            max_energy = np.max(frame_energies) if len(frame_energies) > 0 else 0.0
            
            silence_threshold = 0.01 * max_energy if max_energy > 0 else 0.0
            silent_frames = np.sum(frame_energies <= silence_threshold)
            total_frames = len(frame_energies)
            silence_ratio = float(silent_frames / total_frames) if total_frames > 0 else 0.0
        else:
            silence_ratio = 0.0
            
        speaking_duration = float(duration * (1.0 - silence_ratio))
        
        # 4. Pitch Estimation via Normalized Autocorrelation
        pitch_hz = self._estimate_pitch(y, sr)
        
        # 5. Spectral Centroid
        centroid_hz = self._compute_spectral_centroid(y, sr)
        
        return {
            "duration_sec": round(duration, 3),
            "rms_energy": round(rms, 5),
            "zero_crossing_rate": round(zcr, 5),
            "silence_ratio": round(silence_ratio, 4),
            "speaking_duration": round(speaking_duration, 3),
            "estimated_pitch_hz": round(pitch_hz, 1),
            "spectral_centroid_hz": round(centroid_hz, 1)
        }

    def _estimate_pitch(self, y: np.ndarray, sr: int) -> float:
        """Estimates fundamental frequency (F0) using autocorrelation."""
        if len(y) < int(0.05 * sr):
            return 0.0
            
        # Focus on voiced segment in the middle
        mid = len(y) // 2
        segment_len = int(0.04 * sr)  # 40ms window
        segment = y[mid : mid + segment_len]
        
        if len(segment) < segment_len or np.std(segment) < 1e-4:
            return 0.0
            
        # Autocorrelation
        corr = signal.correlate(segment, segment, mode="full")
        corr = corr[len(corr) // 2 :]
        
        # Search range for human voice pitch (70 Hz to 400 Hz)
        min_lag = int(sr / 400.0)
        max_lag = int(sr / 70.0)
        
        if max_lag >= len(corr):
            max_lag = len(corr) - 1
            
        if min_lag >= max_lag:
            return 0.0
            
        peak_lag = min_lag + np.argmax(corr[min_lag:max_lag])
        if peak_lag > 0 and corr[peak_lag] > 0.3 * corr[0]:
            return float(sr / peak_lag)
            
        return 0.0

    def _compute_spectral_centroid(self, y: np.ndarray, sr: int) -> float:
        """Computes the center of mass of the power spectrum."""
        if len(y) < 256:
            return 0.0
            
        # Compute magnitude spectrum
        freqs, psd = signal.welch(y, sr, nperseg=min(len(y), 1024))
        total_power = np.sum(psd)
        
        if total_power <= 1e-9:
            return 0.0
            
        centroid = np.sum(freqs * psd) / total_power
        return float(centroid)

