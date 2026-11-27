"""
Automated Speaking Assessment & Weakness-Driven Improvement Tracking Engine
INT395 University Project - VocalCoach AI

Implements research-grounded, multi-dimensional speech evaluation:
1. Audio Validation & Acoustic Profiling (Fluency, Vocal Delivery, Pauses)
2. Speech-to-Text Transcription via SpeechRecognition (Google ASR)
3. Multi-Dimensional Communication Scoring (Fluency, Vocabulary, Answer Structure, Vocal Delivery)
4. Weakness Identification with Empirical Evidence
5. Single Personalized Targeted Improvement Activity
6. Persistent Assessment Session Storage & Before-After Comparative Analytics
"""

import os
import re
import json
import sqlite3
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

import config
from src.preprocessing.audio_preprocessor import AudioPreprocessor
from src.preprocessing.text_preprocessor import TextPreprocessor
from src.speech.transcriber import SpeechTranscriber


# Standard interview questions for pre-post comparative assessment
EVALUATION_QUESTIONS = {
    "initial": {
        "id": "ADAPTIVE_INITIAL_Q1",
        "question": "Tell me about yourself and explain why you would be a good fit for this position.",
        "target_duration_sec": 75, # 60 - 90 seconds
        "min_duration_sec": 10.0,
        "max_duration_sec": 120.0,
        "prompt_type": "Personal Introduction & Fit"
    },
    "second": {
        "id": "ADAPTIVE_SECOND_Q2",
        "question": "Walk me through your key strengths and how an experience from your past prepared you for this role.",
        "target_duration_sec": 75,
        "min_duration_sec": 10.0,
        "max_duration_sec": 120.0,
        "prompt_type": "Strengths & Experience Fit"
    }
}

# Structure indicators for professional interview response rubrics
STRUCTURE_RUBRIC = {
    "introduction": [
        "myself", "i am", "my name", "currently", "background", "graduate", 
        "pursuing", "education", "student", "career"
    ],
    "skills_experience": [
        "experience", "worked", "project", "developed", "built", "skills", 
        "technologies", "learned", "role", "responsibility", "responsible"
    ],
    "supporting_evidence": [
        "for example", "specifically", "achieved", "improved", "such as", 
        "result", "challenge", "solved", "implemented", "demonstrated"
    ],
    "conclusion_fit": [
        "good fit", "this position", "contribute", "excited", "in conclusion", 
        "looking forward", "value", "opportunity", "passion", "fit for"
    ]
}


class AssessmentStorage:
    """
    Lightweight, persistent SQLite storage for adaptive speaking assessment sessions.
    Stores complete session records, metrics, weakness diagnoses, and comparative reports.
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_dir = config.DATA_DIR / "metadata"
            os.makedirs(db_dir, exist_ok=True)
            self.db_path = str(db_dir / "speaking_assessments.db")
        else:
            self.db_path = db_path
        self._init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS adaptive_sessions (
                    session_id TEXT PRIMARY KEY,
                    student_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    identified_weakness TEXT,
                    weakness_evidence TEXT,
                    recommended_activity TEXT,
                    first_recording_meta TEXT,
                    first_assessment TEXT,
                    second_recording_meta TEXT,
                    second_assessment TEXT,
                    comparison_report TEXT
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_student ON adaptive_sessions(student_id)")
            conn.commit()

    def save_session(self, session_data: Dict[str, Any]):
        """Inserts or updates an adaptive assessment session."""
        now = datetime.now().isoformat()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO adaptive_sessions (
                    session_id, student_id, created_at, updated_at, status,
                    identified_weakness, weakness_evidence, recommended_activity,
                    first_recording_meta, first_assessment,
                    second_recording_meta, second_assessment, comparison_report
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    status = excluded.status,
                    identified_weakness = excluded.identified_weakness,
                    weakness_evidence = excluded.weakness_evidence,
                    recommended_activity = excluded.recommended_activity,
                    first_recording_meta = excluded.first_recording_meta,
                    first_assessment = excluded.first_assessment,
                    second_recording_meta = excluded.second_recording_meta,
                    second_assessment = excluded.second_assessment,
                    comparison_report = excluded.comparison_report
            """, (
                session_data["session_id"],
                session_data["student_id"],
                session_data.get("created_at", now),
                now,
                session_data.get("status", "in_progress"),
                session_data.get("identified_weakness"),
                json.dumps(session_data.get("weakness_evidence", {})),
                json.dumps(session_data.get("recommended_activity", {})),
                json.dumps(session_data.get("first_recording_meta", {})),
                json.dumps(session_data.get("first_assessment", {})),
                json.dumps(session_data.get("second_recording_meta", {})),
                json.dumps(session_data.get("second_assessment", {})),
                json.dumps(session_data.get("comparison_report", {}))
            ))
            conn.commit()

    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Loads a single session by session_id."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM adaptive_sessions WHERE session_id = ?", (session_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_dict(row)

    def load_student_sessions(self, student_id: str) -> List[Dict[str, Any]]:
        """Loads all sessions for a specific student, ordered newest first."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM adaptive_sessions 
                WHERE student_id = ? 
                ORDER BY updated_at DESC
            """, (student_id,))
            rows = cursor.fetchall()
            return [self._row_to_dict(r) for r in rows]

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "student_id": row["student_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "status": row["status"],
            "identified_weakness": row["identified_weakness"],
            "weakness_evidence": json.loads(row["weakness_evidence"] or "{}"),
            "recommended_activity": json.loads(row["recommended_activity"] or "{}"),
            "first_recording_meta": json.loads(row["first_recording_meta"] or "{}"),
            "first_assessment": json.loads(row["first_assessment"] or "{}"),
            "second_recording_meta": json.loads(row["second_recording_meta"] or "{}"),
            "second_assessment": json.loads(row["second_assessment"] or "{}"),
            "comparison_report": json.loads(row["comparison_report"] or "{}")
        }


class SpeakingAssessmentEngine:
    """
    Core engine for:
    - Audio and transcript validation
    - Multi-dimensional communication scoring (Fluency, Vocabulary, Structure, Delivery)
    - Identifying the empirical primary weakness
    - Prescribing exactly one targeted practice activity
    - Comparing pre-and-post assessments with calibrated significance bounds
    """

    def __init__(self, db_path: Optional[str] = None):
        self.audio_preprocessor = AudioPreprocessor(target_sr=config.SAMPLE_RATE)
        self.text_preprocessor = TextPreprocessor()
        self.transcriber = SpeechTranscriber()
        self.storage = AssessmentStorage(db_path=db_path)

    # -------------------------------------------------------------------------
    # VALIDATION
    # -------------------------------------------------------------------------
    def validate_audio(self, file_path: str, min_duration: float = 8.0, max_duration: float = 180.0) -> Dict[str, Any]:
        """
        Validates audio file integrity, format, and duration.
        """
        if not file_path or not os.path.exists(file_path):
            return {
                "valid": False,
                "error": "Audio file not found or file path is invalid.",
                "duration_sec": 0.0
            }

        try:
            y, sr, duration = self.audio_preprocessor.load_and_validate(file_path)
        except Exception as e:
            return {
                "valid": False,
                "error": f"Audio format or reading error: {str(e)}",
                "duration_sec": 0.0
            }

        if len(y) == 0 or duration <= 0:
            return {
                "valid": False,
                "error": "The submitted audio recording is empty (contains zero samples).",
                "duration_sec": 0.0
            }

        if duration < min_duration:
            return {
                "valid": False,
                "error": f"Recording duration ({duration:.1f}s) is too short. Please submit a response between 60 and 90 seconds (minimum {min_duration:.0f}s).",
                "duration_sec": round(duration, 2)
            }

        if duration > max_duration:
            return {
                "valid": False,
                "error": f"Recording duration ({duration:.1f}s) exceeds maximum allowed limit ({max_duration:.0f}s).",
                "duration_sec": round(duration, 2)
            }

        return {
            "valid": True,
            "error": None,
            "duration_sec": round(duration, 2),
            "sample_rate": sr
        }

    # -------------------------------------------------------------------------
    # FEATURE EXTRACTION & SPEECH ANALYSIS
    # -------------------------------------------------------------------------
    def analyze_recording(self, file_path: str, external_transcript: Optional[str] = None) -> Dict[str, Any]:
        """
        Processes audio file, runs ASR transcription, and extracts multi-dimensional features.
        """
        val_res = self.validate_audio(file_path)
        if not val_res["valid"]:
            raise ValueError(val_res["error"])

        y, sr, duration = self.audio_preprocessor.load_and_validate(file_path)
        
        # 1. Advanced Acoustic Feature Extraction (Time/Frequency/Energy/Pitch)
        acoustic_features = self._extract_vocal_acoustic_features(y, sr, duration)

        # 2. Transcription (Reuse SpeechTranscriber)
        if external_transcript is not None:
            transcript = external_transcript.strip()
            transcription_source = "provided / manual"
            transcription_success = True
            transcription_error = None
        else:
            asr_res = self.transcriber.transcribe(file_path)
            transcript = asr_res.get("transcript", "").strip()
            transcription_success = asr_res.get("success", False)
            transcription_source = asr_res.get("source", "ASR")
            transcription_error = asr_res.get("error")

        # 3. Linguistic & Structural Features (if transcript available)
        nlp_features = None
        structure_features = None
        if transcription_success and transcript:
            nlp_features = self.text_preprocessor.extract_features(transcript, duration_sec=duration)
            structure_features = self._analyze_answer_structure(transcript)
        else:
            nlp_features = {
                "word_count": 0,
                "unique_word_count": 0,
                "sentence_count": 0,
                "avg_sentence_length": 0.0,
                "vocabulary_diversity": 0.0,
                "filler_word_count": 0,
                "filler_word_ratio": 0.0,
                "detected_fillers": {},
                "star_score": 0.0,
                "star_components": {},
                "speaking_pace_wpm": 0.0
            }
            structure_features = {
                "has_introduction": False,
                "has_skills_experience": False,
                "has_supporting_evidence": False,
                "has_conclusion": False,
                "rubric_matches": {},
                "organization_score": 0.0
            }

        # 4. Dimension-Wise Scoring & Overall Synthesis
        scoring_result = self._calculate_dimension_scores(
            acoustic=acoustic_features,
            nlp=nlp_features,
            structure=structure_features,
            transcription_available=transcription_success and bool(transcript),
            duration_sec=duration
        )

        return {
            "duration_sec": duration,
            "transcription_success": transcription_success,
            "transcription_source": transcription_source,
            "transcription_error": transcription_error,
            "transcript": transcript,
            "acoustic_features": acoustic_features,
            "nlp_features": nlp_features,
            "structure_features": structure_features,
            "scoring": scoring_result
        }

    def _extract_vocal_acoustic_features(self, y: np.ndarray, sr: int, duration: float) -> Dict[str, Any]:
        """
        Extracts foundational acoustic features including pitch variation, energy dynamics,
        and pause patterns without assuming emotional or psychological traits.
        """
        # RMS Energy & dynamics
        frame_len = int(0.025 * sr)
        hop_len = int(0.010 * sr)
        
        frames = [y[i:i + frame_len] for i in range(0, max(1, len(y) - frame_len), hop_len)]
        if len(frames) > 0:
            frame_rms = np.array([np.sqrt(np.mean(f ** 2)) for f in frames])
            max_rms = np.max(frame_rms) if len(frame_rms) > 0 else 1e-5
            mean_rms = float(np.mean(frame_rms))
            std_rms = float(np.std(frame_rms))
            energy_variation_cov = float(std_rms / (mean_rms + 1e-5)) # Coefficient of variation
            
            # Pause detection based on energy thresholding (calibrated at 8% of max energy)
            silence_thresh = max(1e-4, 0.08 * max_rms)
            is_silent = frame_rms < silence_thresh
            
            # Measure contiguous silent segments (>250ms = pause)
            min_pause_frames = int(0.250 / 0.010)
            pauses = []
            curr_pause_len = 0
            for s in is_silent:
                if s:
                    curr_pause_len += 1
                else:
                    if curr_pause_len >= min_pause_frames:
                        pauses.append(curr_pause_len * 0.010)
                    curr_pause_len = 0
            if curr_pause_len >= min_pause_frames:
                pauses.append(curr_pause_len * 0.010)
                
            pause_count = len(pauses)
            total_pause_duration = float(sum(pauses)) if pauses else 0.0
            avg_pause_duration = float(np.mean(pauses)) if pauses else 0.0
            pauses_per_minute = float((pause_count / max(duration, 0.1)) * 60.0)
            silence_ratio = float(np.sum(is_silent) / len(is_silent)) if len(is_silent) > 0 else 0.0
        else:
            mean_rms = float(np.sqrt(np.mean(y ** 2)))
            energy_variation_cov = 0.0
            pause_count = 0
            total_pause_duration = 0.0
            avg_pause_duration = 0.0
            pauses_per_minute = 0.0
            silence_ratio = 0.0

        # Pitch variation analysis across multiple windows
        pitch_estimates = []
        step_samples = int(0.5 * sr)
        window_samples = int(0.5 * sr)
        for start_idx in range(0, max(1, len(y) - window_samples), step_samples):
            chunk = y[start_idx : start_idx + window_samples]
            p = self.audio_preprocessor._estimate_pitch(chunk, sr)
            if 70.0 <= p <= 400.0:
                pitch_estimates.append(p)
                
        if len(pitch_estimates) >= 3:
            mean_pitch = float(np.mean(pitch_estimates))
            std_pitch = float(np.std(pitch_estimates))
            pitch_variation_cov = float(std_pitch / (mean_pitch + 1e-5))
        else:
            single_pitch = self.audio_preprocessor._estimate_pitch(y, sr)
            mean_pitch = float(single_pitch if single_pitch > 0 else 180.0)
            std_pitch = 0.0
            pitch_variation_cov = 0.0

        # Spectral Centroid (timbral brightness)
        centroid = self.audio_preprocessor._compute_spectral_centroid(y, sr)

        return {
            "rms_energy_mean": round(mean_rms, 5),
            "energy_variation_cov": round(energy_variation_cov, 3),
            "pitch_mean_hz": round(mean_pitch, 1),
            "pitch_std_hz": round(std_pitch, 1),
            "pitch_variation_cov": round(pitch_variation_cov, 3),
            "pause_count": pause_count,
            "pauses_per_minute": round(pauses_per_minute, 1),
            "total_pause_duration_sec": round(total_pause_duration, 2),
            "avg_pause_duration_sec": round(avg_pause_duration, 2),
            "silence_ratio": round(silence_ratio, 3),
            "speaking_duration_sec": round(duration * (1.0 - silence_ratio), 2),
            "spectral_centroid_hz": round(centroid, 1)
        }

    def _analyze_answer_structure(self, transcript: str) -> Dict[str, Any]:
        """
        Evaluates answer organization using a transparent structural rubric:
        Introduction, Skills/Experience, Supporting Evidence, Conclusion.
        """
        text_lower = transcript.lower()
        sentences = self.text_preprocessor.tokenize_sentences(transcript)
        
        matches = {}
        for category, keywords in STRUCTURE_RUBRIC.items():
            matched_kws = [kw for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", text_lower)]
            matches[category] = matched_kws

        has_intro = len(matches["introduction"]) > 0
        has_skills = len(matches["skills_experience"]) > 0
        has_evidence = len(matches["supporting_evidence"]) > 0
        has_conclusion = len(matches["conclusion_fit"]) > 0

        # Structural score calculation (up to 4 core components = 20 pts each, plus sentence flow = 20 pts)
        components_found = sum([has_intro, has_skills, has_evidence, has_conclusion])
        flow_bonus = 20.0 if len(sentences) >= 4 else (len(sentences) * 5.0)
        
        # Base rubric score out of 100
        org_score = (components_found * 20.0) + flow_bonus
        org_score = float(np.clip(org_score, 10.0, 100.0))

        return {
            "has_introduction": has_intro,
            "has_skills_experience": has_skills,
            "has_supporting_evidence": has_evidence,
            "has_conclusion": has_conclusion,
            "rubric_matches": matches,
            "components_found_count": components_found,
            "sentence_count": len(sentences),
            "organization_score": round(org_score, 1)
        }

    # -------------------------------------------------------------------------
    # SCORING METHODOLOGY
    # -------------------------------------------------------------------------
    def _calculate_dimension_scores(self, acoustic: Dict[str, Any],
                                    nlp: Dict[str, Any],
                                    structure: Dict[str, Any],
                                    transcription_available: bool,
                                    duration_sec: float) -> Dict[str, Any]:
        """
        Calculates dimension scores (0-100) and overall communication score using
        empirical normalization formulas. Handles missing transcription safely.
        """
        dimension_scores = {}
        dimension_details = {}

        # ---------------------------------------------------------------------
        # 1. Fluency Score (Target: 120-160 WPM, <4 fillers/min, 4-12 pauses/min)
        # ---------------------------------------------------------------------
        if transcription_available and nlp.get("word_count", 0) > 0:
            wpm = nlp.get("speaking_pace_wpm") or ((nlp["word_count"] / max(duration_sec, 0.1)) * 60.0)
            fillers_per_min = (nlp["filler_word_count"] / max(duration_sec, 0.1)) * 60.0
            
            # WPM sub-score (optimal: 125-155 WPM)
            if 125 <= wpm <= 155:
                wpm_score = 100.0
            elif 100 <= wpm < 125:
                wpm_score = 75.0 + ((wpm - 100) / 25.0) * 25.0
            elif 155 < wpm <= 185:
                wpm_score = 100.0 - ((wpm - 155) / 30.0) * 25.0
            elif wpm < 100:
                wpm_score = max(20.0, 75.0 - ((100 - wpm) / 50.0) * 45.0)
            else: # > 185
                wpm_score = max(20.0, 75.0 - ((wpm - 185) / 50.0) * 45.0)

            # Filler frequency penalty
            if fillers_per_min <= 2.0:
                filler_score = 100.0
            elif fillers_per_min <= 5.0:
                filler_score = 100.0 - ((fillers_per_min - 2.0) / 3.0) * 25.0
            elif fillers_per_min <= 10.0:
                filler_score = 75.0 - ((fillers_per_min - 5.0) / 5.0) * 35.0
            else:
                filler_score = max(15.0, 40.0 - ((fillers_per_min - 10.0) / 5.0) * 25.0)

            # Pause pattern score (natural cadence: 4 to 12 pauses per minute)
            ppm = acoustic.get("pauses_per_minute", 6.0)
            if 4.0 <= ppm <= 12.0:
                pause_score = 100.0
            elif ppm < 4.0:
                pause_score = max(40.0, 70.0 + (ppm / 4.0) * 30.0)
            else:
                pause_score = max(30.0, 100.0 - ((ppm - 12.0) / 10.0) * 40.0)

            fluency_score = (0.45 * wpm_score) + (0.40 * filler_score) + (0.15 * pause_score)
            fluency_details = {
                "speaking_pace_wpm": round(wpm, 1),
                "filler_word_count": nlp["filler_word_count"],
                "fillers_per_minute": round(fillers_per_min, 1),
                "pauses_per_minute": round(ppm, 1),
                "wpm_subscore": round(wpm_score, 1),
                "filler_subscore": round(filler_score, 1),
                "pause_subscore": round(pause_score, 1)
            }
            dimension_scores["fluency"] = round(float(np.clip(fluency_score, 10.0, 100.0)), 1)
            dimension_details["fluency"] = fluency_details
        else:
            # Transcription unavailable: Fluency based purely on acoustic pauses and speaking ratio
            silence_ratio = acoustic.get("silence_ratio", 0.2)
            ppm = acoustic.get("pauses_per_minute", 6.0)
            if 0.10 <= silence_ratio <= 0.35 and 4.0 <= ppm <= 14.0:
                acoustic_fluency = 80.0
            else:
                acoustic_fluency = 55.0
            dimension_scores["fluency"] = acoustic_fluency
            dimension_details["fluency"] = {
                "note": "Acoustic-only estimate (ASR transcript unavailable)",
                "pauses_per_minute": round(ppm, 1),
                "silence_ratio": round(silence_ratio, 3)
            }

        # ---------------------------------------------------------------------
        # 2. Vocabulary Score (Length-calibrated TTR and vocabulary richness)
        # ---------------------------------------------------------------------
        if transcription_available and nlp.get("word_count", 0) > 0:
            words = nlp["word_count"]
            unique = nlp["unique_word_count"]
            raw_ttr = nlp.get("vocabulary_diversity", unique / words if words else 0.0)
            
            # Length-calibrated expectation: longer speeches naturally have lower raw TTR
            # Expected TTR curve: ~0.70 for 50 words, ~0.55 for 120 words, ~0.45 for 200 words
            expected_ttr = 0.85 / (1.0 + 0.005 * words)
            relative_ttr_ratio = raw_ttr / (expected_ttr + 1e-5)

            if relative_ttr_ratio >= 1.05:
                ttr_score = 100.0
            elif relative_ttr_ratio >= 0.85:
                ttr_score = 75.0 + ((relative_ttr_ratio - 0.85) / 0.20) * 25.0
            elif relative_ttr_ratio >= 0.65:
                ttr_score = 50.0 + ((relative_ttr_ratio - 0.65) / 0.20) * 25.0
            else:
                ttr_score = max(20.0, 50.0 * (relative_ttr_ratio / 0.65))

            # Length depth score (minimum 70 words for a 60s answer)
            if words >= 100:
                depth_score = 100.0
            elif words >= 60:
                depth_score = 65.0 + ((words - 60) / 40.0) * 35.0
            else:
                depth_score = max(20.0, (words / 60.0) * 65.0)

            vocab_score = (0.65 * ttr_score) + (0.35 * depth_score)
            dimension_scores["vocabulary"] = round(float(np.clip(vocab_score, 15.0, 100.0)), 1)
            dimension_details["vocabulary"] = {
                "total_words": words,
                "unique_words": unique,
                "type_token_ratio": round(raw_ttr, 3),
                "expected_ttr": round(expected_ttr, 3),
                "relative_richness_ratio": round(relative_ttr_ratio, 2)
            }
        else:
            dimension_scores["vocabulary"] = None # Explicitly unsupported without transcript
            dimension_details["vocabulary"] = {
                "supported": False,
                "reason": "Text transcript required for lexical and Type-Token Ratio analysis."
            }

        # ---------------------------------------------------------------------
        # 3. Answer Structure Score (Introduction, Skills, Evidence, Conclusion)
        # ---------------------------------------------------------------------
        if transcription_available and nlp.get("word_count", 0) > 0:
            org_score = structure.get("organization_score", 50.0)
            dimension_scores["answer_structure"] = round(float(np.clip(org_score, 10.0, 100.0)), 1)
            dimension_details["answer_structure"] = {
                "has_introduction": structure.get("has_introduction", False),
                "has_skills_experience": structure.get("has_skills_experience", False),
                "has_supporting_evidence": structure.get("has_supporting_evidence", False),
                "has_conclusion": structure.get("has_conclusion", False),
                "components_found": structure.get("components_found_count", 0),
                "sentence_count": structure.get("sentence_count", 0)
            }
        else:
            dimension_scores["answer_structure"] = None
            dimension_details["answer_structure"] = {
                "supported": False,
                "reason": "Text transcript required for structural and rubric analysis."
            }

        # ---------------------------------------------------------------------
        # 4. Vocal Delivery Score (Pitch dynamics, energy variation, cadence)
        # ---------------------------------------------------------------------
        # Pitch variation coefficient of variation (0.12 - 0.28 is natural, expressive speech)
        p_cov = acoustic.get("pitch_variation_cov", 0.15)
        if 0.12 <= p_cov <= 0.30:
            pitch_dyn_score = 95.0
        elif 0.07 <= p_cov < 0.12:
            pitch_dyn_score = 70.0 + ((p_cov - 0.07) / 0.05) * 25.0
        elif p_cov < 0.07:
            pitch_dyn_score = max(30.0, (p_cov / 0.07) * 70.0) # Monotone
        else: # High volatility
            pitch_dyn_score = max(50.0, 95.0 - ((p_cov - 0.30) / 0.20) * 40.0)

        # Energy variation (0.35 - 0.70 is dynamic vocal projection)
        e_cov = acoustic.get("energy_variation_cov", 0.45)
        if 0.30 <= e_cov <= 0.70:
            energy_dyn_score = 95.0
        elif e_cov < 0.30:
            energy_dyn_score = max(35.0, (e_cov / 0.30) * 85.0)
        else:
            energy_dyn_score = max(55.0, 95.0 - ((e_cov - 0.70) / 0.30) * 35.0)

        # Pause duration discipline (pauses between 0.4s and 1.2s sound deliberate)
        avg_pause = acoustic.get("avg_pause_duration_sec", 0.6)
        if 0.35 <= avg_pause <= 1.20:
            pause_qual_score = 95.0
        elif avg_pause < 0.35:
            pause_qual_score = 75.0
        else: # Unusually long hesitations
            pause_qual_score = max(35.0, 95.0 - ((avg_pause - 1.20) / 1.5) * 55.0)

        delivery_score = (0.40 * pitch_dyn_score) + (0.35 * energy_dyn_score) + (0.25 * pause_qual_score)
        dimension_scores["vocal_delivery"] = round(float(np.clip(delivery_score, 15.0, 100.0)), 1)
        dimension_details["vocal_delivery"] = {
            "pitch_variation_cov": round(p_cov, 3),
            "energy_variation_cov": round(e_cov, 3),
            "avg_pause_duration_sec": round(avg_pause, 2),
            "pitch_dyn_subscore": round(pitch_dyn_score, 1),
            "energy_dyn_subscore": round(energy_dyn_score, 1),
            "pause_qual_subscore": round(pause_qual_score, 1)
        }

        # ---------------------------------------------------------------------
        # 5. Overall Synthesis Score (Weighted from valid dimensions only)
        # ---------------------------------------------------------------------
        weights = {
            "fluency": 0.30,
            "vocabulary": 0.25,
            "answer_structure": 0.25,
            "vocal_delivery": 0.20
        }

        valid_dims = {k: v for k, v in dimension_scores.items() if v is not None}
        if valid_dims:
            total_active_weight = sum([weights[k] for k in valid_dims.keys()])
            overall_score = sum([valid_dims[k] * (weights[k] / total_active_weight) for k in valid_dims.keys()])
            overall_score = round(float(overall_score), 1)
        else:
            overall_score = 50.0

        performance_level = self._get_performance_level(overall_score)

        return {
            "overall_score": overall_score,
            "performance_level": performance_level,
            "dimension_scores": dimension_scores,
            "dimension_details": dimension_details,
            "active_dimensions": list(valid_dims.keys()),
            "scoring_methodology": (
                "Calculated as a calibrated composite: Fluency (30%), Vocabulary (25%), "
                "Answer Structure (25%), and Vocal Delivery (20%). If transcription is unavailable, "
                "overall score dynamically re-weights across available empirical acoustic metrics."
            )
        }

    def _get_performance_level(self, score: float) -> str:
        """Transparent performance tier classification."""
        if score >= 85.0:
            return "Excellent"
        elif score >= 70.0:
            return "Good"
        elif score >= 55.0:
            return "Average"
        else:
            return "Needs Improvement"

    # -------------------------------------------------------------------------
    # WEAKNESS IDENTIFICATION & SINGLE TARGETED ACTIVITY
    # -------------------------------------------------------------------------
    def identify_main_weakness(self, scoring_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compares supported communication dimension scores, identifies the empirical
        lowest scoring dimension, and extracts specific metric evidence.
        """
        dim_scores = {k: v for k, v in scoring_result["dimension_scores"].items() if v is not None}
        dim_details = scoring_result.get("dimension_details", {})

        if not dim_scores:
            return {
                "weakness_key": "insufficient_evidence",
                "weakness_name": "Insufficient Evidence",
                "score": 0.0,
                "explanation": "Not enough valid dimensions were available to determine a primary weakness.",
                "evidence": []
            }

        # Identify lowest dimension
        weakest_key = min(dim_scores, key=dim_scores.get)
        weakest_score = dim_scores[weakest_key]

        human_names = {
            "fluency": "Fluency & Speech Continuity",
            "vocabulary": "Vocabulary Diversity & Lexical Depth",
            "answer_structure": "Answer Organization & Rubric Structure",
            "vocal_delivery": "Vocal Delivery & Dynamic Expression"
        }

        weakness_name = human_names.get(weakest_key, weakest_key.title())
        evidence = []
        explanation = ""

        if weakest_key == "fluency":
            det = dim_details.get("fluency", {})
            f_count = det.get("filler_word_count", 0)
            f_rate = det.get("fillers_per_minute", 0.0)
            pace = det.get("speaking_pace_wpm", 0.0)
            explanation = "Your fluency score was lowered by frequent disfluencies or speaking pace deviations."
            evidence.append(f"{f_count} filler words detected.")
            evidence.append(f"{f_rate:.1f} filler words per minute (target is < 3/min).")
            if pace > 0:
                evidence.append(f"Speaking pace of {pace:.1f} WPM (ideal professional window is 125–155 WPM).")

        elif weakest_key == "vocabulary":
            det = dim_details.get("vocabulary", {})
            ttr = det.get("type_token_ratio", 0.0)
            total_w = det.get("total_words", 0)
            unique_w = det.get("unique_words", 0)
            explanation = "Your vocabulary diversity is lower than expected for an interview response of this length."
            evidence.append(f"Type-Token Ratio (TTR) is {ttr:.3f} across {total_w} total spoken words.")
            evidence.append(f"{unique_w} unique words used; repetitive terminology was observed.")

        elif weakest_key == "answer_structure":
            det = dim_details.get("answer_structure", {})
            intro = det.get("has_introduction", False)
            skills = det.get("has_skills_experience", False)
            evidence_comp = det.get("has_supporting_evidence", False)
            conclusion = det.get("has_conclusion", False)
            missing = []
            if not intro: missing.append("Explicit introductory statement")
            if not skills: missing.append("Clear articulation of specific skills or technical background")
            if not evidence_comp: missing.append("Concrete supporting examples or achievements")
            if not conclusion: missing.append("Conclusive synthesis explaining fit for the position")
            explanation = "Your response lacks one or more key interview structural components."
            for m in missing:
                evidence.append(f"Missing component: {m}.")
            evidence.append(f"Detected {det.get('components_found', 0)} of 4 required rubric sections.")

        elif weakest_key == "vocal_delivery":
            det = dim_details.get("vocal_delivery", {})
            p_cov = det.get("pitch_variation_cov", 0.0)
            e_cov = det.get("energy_variation_cov", 0.0)
            avg_p = det.get("avg_pause_duration_sec", 0.0)
            explanation = "Vocal dynamics showed constrained pitch inflection, energy modulation, or hesitation."
            evidence.append(f"Pitch variation coefficient: {p_cov:.3f} (values < 0.10 indicate monotone inflection).")
            evidence.append(f"Energy modulation coefficient: {e_cov:.3f}.")
            evidence.append(f"Average pause length: {avg_p:.2f} seconds.")

        return {
            "weakness_key": weakest_key,
            "weakness_name": weakness_name,
            "score": weakest_score,
            "explanation": explanation,
            "evidence": evidence
        }

    def get_single_improvement_activity(self, weakness_key: str) -> Dict[str, Any]:
        """
        Prescribes exactly ONE high-impact, 5-minute targeted practice activity.
        """
        activities = {
            "fluency": {
                "title": "Deliberate Silence & Pause Replacement Drill",
                "estimated_time": "5 Minutes",
                "why_selected": "Targets elevated filler-word frequency and irregular speaking pace.",
                "instructions": (
                    "1. Set a 1-minute timer on your phone.\n"
                    "2. Speak on a topic you know well (e.g., your favorite project or college course).\n"
                    "3. Whenever you feel an urge to say 'um', 'uh', or 'like', close your lips and take a silent 1-second breath.\n"
                    "4. Notice how intentional pauses sound confident and eliminate clutter."
                ),
                "target_focus": "Replace vocalized fillers with silent breath pauses."
            },
            "vocabulary": {
                "title": "Lexical Expansion & Synonym Substitution Drill",
                "estimated_time": "5 Minutes",
                "why_selected": "Targets low vocabulary diversity (TTR) and repetitive phrasing.",
                "instructions": (
                    "1. Review your answer transcript and identify words repeated more than twice (e.g., 'good', 'worked', 'things').\n"
                    "2. Select 3 stronger domain-specific alternatives (e.g., 'effective', 'implemented', 'technical architecture').\n"
                    "3. Deliver a 60-second summary using the new vocabulary without reusing any descriptive adjective."
                ),
                "target_focus": "Elevate Type-Token Ratio through deliberate synonym variation."
            },
            "answer_structure": {
                "title": "Three-Part Anchor Framework Drill (Intro-Core-Fit)",
                "estimated_time": "5 Minutes",
                "why_selected": "Targets incomplete rubric sections (missing intro, evidence, or conclusion).",
                "instructions": (
                    "1. Jot down three bullet points:\n"
                    "   • Introduction: 'I am a [Degree/Role] with experience in [Field]...'\n"
                    "   • Core Evidence: 'For example, in my recent project, I built... which achieved...'\n"
                    "   • Position Fit: 'This makes me a strong fit for this position because I can immediately contribute to...'\n"
                    "2. Deliver your response following this 3-part sequence strictly."
                ),
                "target_focus": "Deliver all four rubric anchors with logical transitions."
            },
            "vocal_delivery": {
                "title": "Vocal Inflection & Dynamic Projection Drill",
                "estimated_time": "5 Minutes",
                "why_selected": "Targets flat vocal modulation and monotone pitch patterns.",
                "instructions": (
                    "1. Select a 3-sentence technical statement.\n"
                    "2. Underline 1 critical keyword in each sentence.\n"
                    "3. Read aloud, raising your vocal pitch slightly and projecting on the underlined words.\n"
                    "4. Smile slightly while speaking to naturally elevate acoustic resonance."
                ),
                "target_focus": "Enhance acoustic dynamic range and pitch variation."
            }
        }

        default_act = {
            "title": "Structured Answer Practice Drill",
            "estimated_time": "5 Minutes",
            "why_selected": "General communication reinforcement.",
            "instructions": "Deliver a concise 60-second overview focusing on clarity, steady pace, and structured points.",
            "target_focus": "Overall speech delivery."
        }

        return activities.get(weakness_key, default_act)

    # -------------------------------------------------------------------------
    # BEFORE-AND-AFTER COMPARATIVE ANALYTICS
    # -------------------------------------------------------------------------
    def compare_assessments(self, first_eval: Dict[str, Any], second_eval: Dict[str, Any],
                            targeted_weakness_key: str) -> Dict[str, Any]:
        """
        Generates calibrated comparative analysis between pre-and-post assessments.
        Distinguishes: Improved (+5 pts), No significant change (-4.9 to +4.9 pts),
        Declined (< -5 pts), Insufficient evidence.
        """
        score_initial = first_eval["scoring"]["overall_score"]
        score_second = second_eval["scoring"]["overall_score"]
        overall_delta = round(score_second - score_initial, 1)

        first_dims = first_eval["scoring"]["dimension_scores"]
        second_dims = second_eval["scoring"]["dimension_scores"]

        dimension_comparison = {}
        all_keys = set(first_dims.keys()).union(set(second_dims.keys()))
        for k in all_keys:
            s1 = first_dims.get(k)
            s2 = second_dims.get(k)
            if s1 is not None and s2 is not None:
                diff = round(s2 - s1, 1)
                dimension_comparison[k] = {
                    "initial": s1,
                    "second": s2,
                    "delta": diff,
                    "status": "Improved" if diff >= 5.0 else ("Declined" if diff <= -5.0 else "Stable")
                }
            else:
                dimension_comparison[k] = {
                    "initial": s1,
                    "second": s2,
                    "delta": None,
                    "status": "Insufficient Evidence"
                }

        # Target weakness delta
        target_comp = dimension_comparison.get(targeted_weakness_key, {})
        target_delta = target_comp.get("delta")

        # Significance thresholding (conservative 5.0 point threshold prevents noise false-positives)
        SIGNIFICANCE_THRESHOLD = 5.0
        if target_delta is not None:
            if target_delta >= SIGNIFICANCE_THRESHOLD:
                overall_status = "Improved"
                summary_statement = (
                    f"Observed positive change: Your score in the targeted weakness ({targeted_weakness_key.title()}) "
                    f"increased by {target_delta:+.1f} points (from {target_comp['initial']} to {target_comp['second']})."
                )
            elif target_delta <= -SIGNIFICANCE_THRESHOLD:
                overall_status = "Declined"
                summary_statement = (
                    f"Observed decline: Your score in {targeted_weakness_key.title()} decreased by {abs(target_delta):.1f} points. "
                    "Further focused practice is recommended."
                )
            else:
                overall_status = "No significant change detected"
                summary_statement = (
                    f"No significant change detected: The score difference of {target_delta:+.1f} points falls within "
                    f"the normal test-retest variation band (±{SIGNIFICANCE_THRESHOLD:.1f} points)."
                )
        else:
            if overall_delta >= SIGNIFICANCE_THRESHOLD:
                overall_status = "Improved"
                summary_statement = f"Observed overall score increase of {overall_delta:+.1f} points between attempts."
            elif overall_delta <= -SIGNIFICANCE_THRESHOLD:
                overall_status = "Declined"
                summary_statement = f"Observed overall score decrease of {overall_delta:+.1f} points between attempts."
            else:
                overall_status = "No significant change detected"
                summary_statement = f"Overall score change of {overall_delta:+.1f} points falls within the stable variation margin."

        return {
            "initial_overall_score": score_initial,
            "second_overall_score": score_second,
            "overall_delta": overall_delta,
            "targeted_weakness": targeted_weakness_key,
            "target_weakness_delta": target_delta,
            "dimension_comparison": dimension_comparison,
            "improvement_status": overall_status,
            "summary_statement": summary_statement,
            "comparability_note": (
                "Assessments were processed using identical acoustic pipelines and normalization rules. "
                "Minor variance may stem from natural speech variations between distinct interview questions."
            )
        }
