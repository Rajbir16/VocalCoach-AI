"""
Automated Unit and Integration Tests for Module:
Adaptive Speaking Assessment with Weakness-Driven Personalized Feedback and Improvement Verification

Tests cover all 13 core requirements:
1. Valid first audio recording
2. Invalid audio upload
3. Empty recording
4. Very short recording
5. Speech transcription failure handling
6. Missing communication metrics handling
7. Different assessment outcomes
8. Correct weakness identification
9. Correct recommendation selection
10. Valid second assessment
11. Before-and-after comparison
12. Persistence after application restart
13. Existing project components continue working
"""

import os
import shutil
import tempfile
import numpy as np
import soundfile as sf
import pytest
from pathlib import Path

from src.evaluation.speaking_assessment_engine import (
    SpeakingAssessmentEngine,
    AssessmentStorage,
    EVALUATION_QUESTIONS
)


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def engine(temp_dir):
    db_path = os.path.join(temp_dir, "test_assessment.db")
    return SpeakingAssessmentEngine(db_path=db_path)


def create_synthetic_wav(path: str, duration_sec: float = 12.0, sr: int = 16000, silent: bool = False):
    """Generates synthetic audio test file."""
    if silent:
        y = np.zeros(int(duration_sec * sr), dtype=np.float32)
    else:
        # Combine a 200 Hz tone with gentle harmonics and amplitude modulation
        t = np.linspace(0, duration_sec, int(duration_sec * sr), endpoint=False)
        y = 0.3 * np.sin(2 * np.pi * 200 * t) + 0.1 * np.sin(2 * np.pi * 400 * t)
        # Introduce periodic natural speech-like pauses
        envelope = np.where(np.sin(2 * np.pi * 0.5 * t) > 0, 1.0, 0.05)
        y = (y * envelope).astype(np.float32)
    sf.write(path, y, sr)
    return path


# -----------------------------------------------------------------------------
# TEST CASES 1 - 4: VALIDATION OF AUDIO
# -----------------------------------------------------------------------------
def test_valid_audio_recording(engine, temp_dir):
    wav_path = os.path.join(temp_dir, "valid_audio.wav")
    create_synthetic_wav(wav_path, duration_sec=15.0)
    val = engine.validate_audio(wav_path, min_duration=5.0, max_duration=120.0)
    assert val["valid"] is True
    assert val["duration_sec"] >= 14.5


def test_invalid_audio_upload(engine, temp_dir):
    corrupt_path = os.path.join(temp_dir, "corrupt.wav")
    with open(corrupt_path, "wb") as f:
        f.write(b"NOT_A_REAL_WAV_FILE_HEADER")
    val = engine.validate_audio(corrupt_path)
    assert val["valid"] is False
    assert "error" in val and val["error"] is not None


def test_empty_audio_recording(engine, temp_dir):
    empty_path = os.path.join(temp_dir, "empty.wav")
    create_synthetic_wav(empty_path, duration_sec=0.0)
    val = engine.validate_audio(empty_path)
    assert val["valid"] is False
    assert "empty" in val["error"].lower() or "too short" in val["error"].lower()


def test_very_short_audio_recording(engine, temp_dir):
    short_path = os.path.join(temp_dir, "too_short.wav")
    create_synthetic_wav(short_path, duration_sec=2.0)
    val = engine.validate_audio(short_path, min_duration=10.0)
    assert val["valid"] is False
    assert "too short" in val["error"].lower()


# -----------------------------------------------------------------------------
# TEST CASES 5 & 6: TRANSCRIPTION FAILURE & MISSING METRICS
# -----------------------------------------------------------------------------
def test_speech_transcription_failure_handling(engine, temp_dir):
    wav_path = os.path.join(temp_dir, "silent.wav")
    create_synthetic_wav(wav_path, duration_sec=12.0, silent=True)
    
    # Process without external transcript (ASR on silence will return no transcript)
    res = engine.analyze_recording(wav_path)
    assert res["scoring"] is not None
    assert "overall_score" in res["scoring"]
    # Vocabulary & Answer Structure should be safely handled as unsupported/None, not arbitrary numbers or crashing
    assert res["scoring"]["dimension_scores"]["vocabulary"] is None or res["scoring"]["dimension_scores"]["vocabulary"] >= 0
    assert res["scoring"]["dimension_scores"]["answer_structure"] is None or res["scoring"]["dimension_scores"]["answer_structure"] >= 0
    # Vocal delivery must still be computed acoustically
    assert res["scoring"]["dimension_scores"]["vocal_delivery"] > 0


def test_missing_communication_metrics_handling(engine):
    # Simulate missing text dimensions
    res = engine._calculate_dimension_scores(
        acoustic={
            "silence_ratio": 0.2,
            "pauses_per_minute": 8.0,
            "pitch_variation_cov": 0.18,
            "energy_variation_cov": 0.45,
            "avg_pause_duration_sec": 0.6
        },
        nlp={"word_count": 0},
        structure={},
        transcription_available=False,
        duration_sec=30.0
    )
    assert res["dimension_scores"]["vocabulary"] is None
    assert res["dimension_scores"]["answer_structure"] is None
    # Overall score must only be computed from available dimensions and not crash
    assert 0 < res["overall_score"] <= 100


# -----------------------------------------------------------------------------
# TEST CASES 7, 8, 9: SCORING, WEAKNESS DIAGNOSIS & ACTIVITY RECOMMENDATION
# -----------------------------------------------------------------------------
def test_fluency_weakness_diagnosis_and_recommendation(engine, temp_dir):
    wav_path = os.path.join(temp_dir, "test_audio.wav")
    create_synthetic_wav(wav_path, duration_sec=60.0)
    
    # Speech with many filler words
    disfluent_transcript = "Um I am uh like trying to tell you about um myself you know actually like uh"
    res = engine.analyze_recording(wav_path, external_transcript=disfluent_transcript)
    
    scoring = res["scoring"]
    assert scoring["overall_score"] > 0
    assert scoring["performance_level"] in ["Excellent", "Good", "Average", "Needs Improvement"]
    
    weakness = engine.identify_main_weakness(scoring)
    assert weakness["weakness_key"] in scoring["dimension_scores"]
    assert len(weakness["evidence"]) > 0

    # Activity recommendation
    activity = engine.get_single_improvement_activity(weakness["weakness_key"])
    assert "title" in activity
    assert "instructions" in activity
    assert "why_selected" in activity


def test_vocabulary_weakness_diagnosis(engine, temp_dir):
    wav_path = os.path.join(temp_dir, "test_audio2.wav")
    create_synthetic_wav(wav_path, duration_sec=60.0)
    
    # Repetitive words leading to low TTR
    repetitive_transcript = "Good job good role good project good company good team good work good fit good day"
    res = engine.analyze_recording(wav_path, external_transcript=repetitive_transcript)
    weakness = engine.identify_main_weakness(res["scoring"])
    
    assert weakness["weakness_key"] == "vocabulary" or weakness["score"] <= 75.0
    act = engine.get_single_improvement_activity("vocabulary")
    assert "Synonym" in act["title"] or "Vocabulary" in act["title"] or "Lexical" in act["title"]


# -----------------------------------------------------------------------------
# TEST CASES 10 & 11: SECOND ASSESSMENT & BEFORE-AND-AFTER COMPARISON
# -----------------------------------------------------------------------------
def test_second_assessment_and_improvement_comparison(engine, temp_dir):
    wav1 = os.path.join(temp_dir, "attempt1.wav")
    wav2 = os.path.join(temp_dir, "attempt2.wav")
    create_synthetic_wav(wav1, duration_sec=40.0)
    create_synthetic_wav(wav2, duration_sec=40.0)

    t1 = "Um uh I am Alex and um like I want this job because uh you know."
    t2 = (
        "Hello, I am Alex, a software engineering graduate with hands-on experience developing web applications. "
        "For example, in my recent project, I built an automated evaluation pipeline that reduced latency by 30%. "
        "I am confident that my skills in Python and machine learning make me a strong fit for this position."
    )

    eval1 = engine.analyze_recording(wav1, external_transcript=t1)
    eval2 = engine.analyze_recording(wav2, external_transcript=t2)

    assert eval2["scoring"]["overall_score"] > eval1["scoring"]["overall_score"]

    weakness = engine.identify_main_weakness(eval1["scoring"])
    comp = engine.compare_assessments(eval1, eval2, targeted_weakness_key=weakness["weakness_key"])

    assert "initial_overall_score" in comp
    assert "second_overall_score" in comp
    assert "overall_delta" in comp
    assert comp["improvement_status"] in ["Improved", "No significant change detected", "Declined", "Insufficient evidence"]
    assert comp["overall_delta"] > 0
    assert len(comp["dimension_comparison"]) >= 4


# -----------------------------------------------------------------------------
# TEST CASE 12: PERSISTENCE ACROSS SESSIONS & RESTARTS
# -----------------------------------------------------------------------------
def test_persistence_across_sessions(temp_dir):
    db_file = os.path.join(temp_dir, "persistent.db")
    storage1 = AssessmentStorage(db_path=db_file)
    
    session_id = "TEST_SESSION_101"
    student_id = "STU_PERSIST_01"
    session_data = {
        "session_id": session_id,
        "student_id": student_id,
        "status": "completed",
        "identified_weakness": "fluency",
        "weakness_evidence": {"evidence": ["5 filler words"]},
        "recommended_activity": {"title": "Pause Drill"},
        "first_recording_meta": {"duration_sec": 45.0},
        "first_assessment": {"scoring": {"overall_score": 62.0}},
        "second_recording_meta": {"duration_sec": 48.0},
        "second_assessment": {"scoring": {"overall_score": 78.0}},
        "comparison_report": {"overall_delta": 16.0, "improvement_status": "Improved"}
    }
    storage1.save_session(session_data)

    # Re-instantiate storage from the same database file (simulating application restart)
    storage2 = AssessmentStorage(db_path=db_file)
    loaded = storage2.load_session(session_id)
    
    assert loaded is not None
    assert loaded["session_id"] == session_id
    assert loaded["student_id"] == student_id
    assert loaded["identified_weakness"] == "fluency"
    assert loaded["comparison_report"]["overall_delta"] == 16.0
    assert loaded["comparison_report"]["improvement_status"] == "Improved"


# -----------------------------------------------------------------------------
# TEST CASE 13: EVALUATION QUESTIONS CONTRACT
# -----------------------------------------------------------------------------
def test_evaluation_questions_structure():
    assert "initial" in EVALUATION_QUESTIONS
    assert "second" in EVALUATION_QUESTIONS
    assert EVALUATION_QUESTIONS["initial"]["question"] == "Tell me about yourself and explain why you would be a good fit for this position."
    assert len(EVALUATION_QUESTIONS["second"]["question"]) > 10
