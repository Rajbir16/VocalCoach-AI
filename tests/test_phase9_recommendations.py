"""
Test Suite for Phase 9: Personalized Recommendation Engine
INT395 University Project
"""

import pytest
from pathlib import Path
from src.recommendations.recommendation_engine import RecommendationEngine, INTERVIEW_QUESTIONS

def test_recommendation_engine_initialization(tmp_path):
    engine = RecommendationEngine(storage_dir=str(tmp_path))
    assert engine.storage_dir == tmp_path
    assert tmp_path.exists()

def test_recommendation_detection_rules():
    engine = RecommendationEngine()
    
    # Test high noise triggering
    noisy_features = {"noise_level": 0.85, "energy": 0.6, "clarity_index": 0.5}
    recs = engine.analyze_features(noisy_features)
    assert "high_noise" in recs
    
    # Test low clarity triggering
    unclear_features = {"noise_level": 0.1, "energy": 0.2, "clarity_index": 0.15}
    recs = engine.analyze_features(unclear_features)
    assert "low_clarity" in recs
    assert "low_energy" in recs
    
    # Test high filler ratio triggering
    filler_features = {"filler_word_ratio": 0.12, "vocabulary_diversity": 0.25}
    recs = engine.analyze_features(filler_features)
    assert "high_filler_ratio" in recs
    assert "low_vocabulary" in recs

def test_generate_recommendations_report():
    engine = RecommendationEngine()
    
    sample_features = {
        "noise_level": 0.70,
        "energy": 0.20,
        "clarity_index": 0.18,
        "duration_sec": 2.0,
        "completeness": 0.40,
        "filler_word_ratio": 0.10,
        "vocabulary_diversity": 0.20,
        "star_score": 0.0,
        "speaking_pace_wpm": 80
    }
    
    report = engine.generate_recommendations(sample_features, predicted_score=4.5)
    assert "timestamp" in report
    assert report["predicted_score"] == 4.5
    assert report["num_issues_found"] > 0
    assert report["proficiency_level"] in ["beginner", "developing", "intermediate", "advanced"]
    assert len(report["recommendations"]) > 0
    
    # High severity recommendations should be ordered first
    first_severity = report["recommendations"][0]["severity"]
    assert first_severity == "high"

def test_student_progress_persistence(tmp_path):
    engine = RecommendationEngine(storage_dir=str(tmp_path))
    student_id = "STU_TEST_001"
    
    report1 = engine.generate_recommendations({"noise_level": 0.8, "energy": 0.2, "clarity_index": 0.2}, predicted_score=5.0)
    engine.save_student_progress(student_id, report1)
    
    report2 = engine.generate_recommendations({"noise_level": 0.2, "energy": 0.6, "clarity_index": 0.55}, predicted_score=7.8)
    engine.save_student_progress(student_id, report2)
    
    history = engine.load_student_history(student_id)
    assert len(history) == 2
    assert history[0]["predicted_score"] == 5.0
    assert history[1]["predicted_score"] == 7.8
    
    summary = engine.get_progress_summary(student_id)
    assert summary["sessions"] == 2
    assert summary["score_improvement"] == 2.8
    assert summary["improving"] is True

def test_interview_question_bank():
    assert "introduction" in INTERVIEW_QUESTIONS
    assert "behavioral" in INTERVIEW_QUESTIONS
    assert "technical" in INTERVIEW_QUESTIONS
    assert "situational" in INTERVIEW_QUESTIONS
    
    for category, q_list in INTERVIEW_QUESTIONS.items():
        assert len(q_list) >= 3
        for q in q_list:
            assert "id" in q
            assert "question" in q
            assert "expected_structure" in q
            assert "time_limit_sec" in q
            assert q["time_limit_sec"] > 0

def test_student_profile_registration(tmp_path):
    engine = RecommendationEngine(storage_dir=str(tmp_path))
    profile = {
        "student_id": "STU_NEW_99",
        "name": "Jane Doe",
        "target_role": "Data Scientist",
        "experience_level": "Fresher"
    }
    engine.save_student_profile("STU_NEW_99", profile)
    loaded = engine.load_student_profile("STU_NEW_99")
    assert loaded is not None
    assert loaded["name"] == "Jane Doe"
    assert loaded["target_role"] == "Data Scientist"
    
    all_students = engine.list_all_students()
    assert len(all_students) >= 1
    assert any(s["student_id"] == "STU_NEW_99" for s in all_students)
