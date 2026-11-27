"""
Tests for Candidate History, Previous Session Persistence, and Speech/Text Response Tracking.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from src.recommendations.recommendation_engine import RecommendationEngine

@pytest.fixture
def temp_engine():
    temp_dir = tempfile.mkdtemp()
    engine = RecommendationEngine(storage_dir=temp_dir)
    yield engine
    shutil.rmtree(temp_dir, ignore_errors=True)

def test_no_previous_session_returns_none(temp_engine):
    assert temp_engine.get_latest_session("NON_EXISTENT_STUDENT") is None

def test_save_and_retrieve_previous_session_details(temp_engine):
    student_id = "STU_TEST_01"
    features = {
        "clarity_index": 0.65,
        "energy": 0.55,
        "noise_level": 0.12,
        "completeness": 0.90,
        "filler_word_ratio": 0.02,
        "vocabulary_diversity": 0.75,
        "star_score": 0.80,
        "speaking_pace_wpm": 140.0,
        "duration_sec": 30.0
    }
    question = "Tell me about yourself and your technical background."
    response_text = "I am a computer science graduate who built automated evaluation pipelines."
    session_type = "Voice Assessment"
    grammar_score = 95
    predicted_score = 8.45

    report = temp_engine.generate_recommendations(
        features=features,
        predicted_score=predicted_score,
        question=question,
        response_text=response_text,
        session_type=session_type,
        grammar_score=grammar_score
    )

    temp_engine.save_student_progress(student_id, report)

    # Retrieve latest session
    latest = temp_engine.get_latest_session(student_id)
    assert latest is not None
    assert latest["question"] == question
    assert latest["response_text"] == response_text
    assert latest["session_type"] == session_type
    assert latest["grammar_score"] == 95
    assert latest["predicted_score"] == 8.45
    assert len(latest["recommendations"]) >= 0

def test_multiple_sessions_ordering(temp_engine):
    student_id = "STU_TEST_02"
    f = {"clarity_index": 0.5, "energy": 0.5, "noise_level": 0.2, "completeness": 0.8}
    
    # Session 1: Written assessment
    rep1 = temp_engine.generate_recommendations(
        features=f, predicted_score=6.5, question="Q1", response_text="Text 1", session_type="Text Assessment", grammar_score=80
    )
    temp_engine.save_student_progress(student_id, rep1)

    # Session 2: Voice assessment
    rep2 = temp_engine.generate_recommendations(
        features=f, predicted_score=7.8, question="Q2", response_text="Voice 2", session_type="Voice Assessment", grammar_score=90
    )
    temp_engine.save_student_progress(student_id, rep2)

    latest = temp_engine.get_latest_session(student_id)
    assert latest["question"] == "Q2"
    assert latest["response_text"] == "Voice 2"
    assert latest["predicted_score"] == 7.8
    assert latest["session_type"] == "Voice Assessment"
    assert latest["grammar_score"] == 90

    all_history = temp_engine.load_student_history(student_id)
    assert len(all_history) == 2
    assert all_history[0]["question"] == "Q1"
    assert all_history[1]["question"] == "Q2"
