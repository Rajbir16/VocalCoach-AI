"""
Personalized Recommendation Engine (Phase 9)
INT395 University Project

Rule-based recommendation system that maps measured acoustic and
linguistic features to actionable communication improvement advice.
Clearly separate from ML prediction — this is a deterministic rule engine.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime


class RecommendationEngine:
    """
    Generates personalized communication improvement recommendations
    based on measured acoustic features and NLP analysis results.

    This is a rule-based system — NOT a trained ML model.
    It applies domain-informed thresholds to categorize weaknesses
    and prescribe targeted practice exercises.
    """

    # Thresholds derived from dataset EDA (Phase 3) distributions
    THRESHOLDS = {
        "noise_level": {"high": 0.6, "medium": 0.3},
        "energy": {"low": 0.3, "medium": 0.5},
        "clarity_index": {"low": 0.25, "medium": 0.45},
        "pitch": {"low": 100.0, "high": 300.0},
        "duration_sec": {"short": 3.0, "long": 12.0},
        "completeness": {"low": 0.5, "medium": 0.7},
        "snr_proxy": {"low": 0.5, "medium": 1.0},
        "pace_proxy": {"slow": 8.0, "fast": 3.0},
        # NLP features (when text is available)
        "filler_word_ratio": {"high": 0.08, "medium": 0.04},
        "vocabulary_diversity": {"low": 0.3, "medium": 0.5},
        "star_score": {"low": 0.25, "medium": 0.5},
        "speaking_pace_wpm": {"slow": 100, "fast": 180},
    }

    RECOMMENDATIONS = {
        "high_noise": {
            "category": "Recording Environment",
            "severity": "high",
            "finding": "High background noise detected in your recording environment.",
            "advice": [
                "Find a quiet room with closed doors and windows for practice.",
                "Use a headset or directional microphone to reduce ambient noise.",
                "Avoid recording near fans, air conditioners, or busy areas.",
                "Consider using noise-dampening materials (cushions, curtains)."
            ],
            "exercise": "Record the same passage in 3 different locations and compare clarity."
        },
        "low_energy": {
            "category": "Voice Projection",
            "severity": "medium",
            "finding": "Your vocal energy is below average — your voice may sound quiet or lacking projection.",
            "advice": [
                "Practice diaphragmatic breathing to support stronger voice projection.",
                "Read aloud for 5 minutes daily, projecting to an imaginary audience 10 feet away.",
                "Record yourself and listen back — aim for a consistent, audible volume.",
                "Avoid whispering or trailing off at the end of sentences."
            ],
            "exercise": "Read a passage at increasing volume levels (1-5 scale) and find your comfortable projection."
        },
        "low_clarity": {
            "category": "Vocal Clarity",
            "severity": "high",
            "finding": "Your clarity index is below the threshold — speech may sound muffled or unclear.",
            "advice": [
                "Practice articulating each word clearly, especially consonants.",
                "Slow down your speaking pace to improve pronunciation.",
                "Open your mouth wider when speaking to project sound clearly.",
                "Use tongue twisters daily: 'She sells seashells by the seashore.'"
            ],
            "exercise": "Record yourself reading a paragraph slowly, then at normal speed. Compare clarity."
        },
        "high_filler_ratio": {
            "category": "Fluency & Filler Words",
            "severity": "medium",
            "finding": "Elevated filler word usage (um, uh, like, you know) detected.",
            "advice": [
                "Replace fillers with deliberate pauses — silence is powerful.",
                "Practice the 'pause and breathe' technique before answering.",
                "Record yourself and count fillers — aim to reduce by 50% each week.",
                "Prepare 2-3 key points before speaking to reduce hesitation."
            ],
            "exercise": "Give a 2-minute impromptu speech on any topic. Count fillers. Repeat until < 3."
        },
        "low_vocabulary": {
            "category": "Vocabulary Richness",
            "severity": "low",
            "finding": "Low vocabulary diversity — responses use repetitive word choices.",
            "advice": [
                "Learn 5 new professional/domain vocabulary words each day.",
                "Use a thesaurus to find alternatives for commonly repeated words.",
                "Read industry articles and note new terminology.",
                "Practice using synonyms: replace 'good' with 'effective', 'excellent', 'impactful'."
            ],
            "exercise": "Rewrite your last response using zero repeated adjectives or verbs."
        },
        "low_star_score": {
            "category": "Response Structure (STAR Method)",
            "severity": "medium",
            "finding": "Your response lacks clear STAR structure (Situation-Task-Action-Result).",
            "advice": [
                "Start with the Situation: 'At my previous role at X, we faced Y...'",
                "Define the Task: 'I was responsible for / My goal was...'",
                "Describe your Actions: 'I implemented / I decided to...'",
                "End with Results: 'This resulted in / The outcome was...'",
                "Use transition phrases between STAR components."
            ],
            "exercise": "Prepare 5 behavioral interview answers using the STAR framework. Time each to 2 minutes."
        },
        "short_response": {
            "category": "Response Depth",
            "severity": "low",
            "finding": "Your response is very short — may appear underprepared or lacking detail.",
            "advice": [
                "Aim for responses between 60-120 seconds in interviews.",
                "Elaborate on your actions and results with specific details.",
                "Use the 'What, So What, Now What' framework for depth.",
                "Include quantifiable results when possible."
            ],
            "exercise": "Take any question and practice answering for exactly 90 seconds using a timer."
        },
        "long_response": {
            "category": "Response Conciseness",
            "severity": "low",
            "finding": "Your response is quite long — may lose the interviewer's attention.",
            "advice": [
                "Edit your responses to stay under 2 minutes.",
                "Lead with your conclusion, then provide supporting details.",
                "Practice the 'headline first' technique — state your main point immediately.",
                "Remove tangential stories that don't directly answer the question."
            ],
            "exercise": "Take your longest answer and cut it to 90 seconds without losing key information."
        },
        "low_completeness": {
            "category": "Response Completeness",
            "severity": "medium",
            "finding": "Your completeness score is low — your response may be incomplete or trail off.",
            "advice": [
                "Always end with a clear concluding statement.",
                "Make sure to address all parts of the question asked.",
                "Use signposting: 'First... Second... Finally...' to stay on track.",
                "Practice listening to the full question before responding."
            ],
            "exercise": "Record yourself answering 3 questions. Check if each answer has a clear beginning, middle, and end."
        },
        "speaking_too_fast": {
            "category": "Speaking Pace",
            "severity": "medium",
            "finding": "Your speaking pace is faster than optimal — may reduce comprehension.",
            "advice": [
                "Aim for 130-160 words per minute for clear communication.",
                "Use intentional pauses after key points.",
                "Practice reading aloud with a metronome or timer.",
                "Take a breath between sentences."
            ],
            "exercise": "Read a 200-word passage in exactly 90 seconds (≈133 WPM). Adjust until natural."
        },
        "speaking_too_slow": {
            "category": "Speaking Pace",
            "severity": "low",
            "finding": "Your speaking pace is slower than typical — may seem hesitant.",
            "advice": [
                "Practice reading aloud to increase fluency.",
                "Reduce pauses between sentences — connect ideas smoothly.",
                "Prepare and rehearse answers to common questions.",
                "Focus on confidence — slow speech can signal uncertainty."
            ],
            "exercise": "Practice delivering a prepared answer at gradually increasing speeds."
        },
    }

    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = Path(storage_dir) if storage_dir else None
        if self.storage_dir:
            os.makedirs(self.storage_dir, exist_ok=True)

    def analyze_features(self, features: Dict[str, float]) -> List[str]:
        """
        Analyze feature values and return a list of triggered recommendation keys.
        """
        triggered = []

        # Acoustic feature checks
        if features.get("noise_level", 0) > self.THRESHOLDS["noise_level"]["high"]:
            triggered.append("high_noise")

        if features.get("energy", 1) < self.THRESHOLDS["energy"]["low"]:
            triggered.append("low_energy")

        if features.get("clarity_index", 1) < self.THRESHOLDS["clarity_index"]["low"]:
            triggered.append("low_clarity")

        if features.get("completeness", 1) < self.THRESHOLDS["completeness"]["low"]:
            triggered.append("low_completeness")

        dur = features.get("duration_sec", 5)
        if dur < self.THRESHOLDS["duration_sec"]["short"]:
            triggered.append("short_response")
        elif dur > self.THRESHOLDS["duration_sec"]["long"]:
            triggered.append("long_response")

        # NLP feature checks (only if text analysis was done)
        if features.get("filler_word_ratio", 0) > self.THRESHOLDS["filler_word_ratio"]["high"]:
            triggered.append("high_filler_ratio")

        if "vocabulary_diversity" in features:
            if features["vocabulary_diversity"] < self.THRESHOLDS["vocabulary_diversity"]["low"]:
                triggered.append("low_vocabulary")

        if "star_score" in features:
            if features["star_score"] < self.THRESHOLDS["star_score"]["low"]:
                triggered.append("low_star_score")

        if "speaking_pace_wpm" in features and features["speaking_pace_wpm"] is not None:
            wpm = features["speaking_pace_wpm"]
            if wpm > self.THRESHOLDS["speaking_pace_wpm"]["fast"]:
                triggered.append("speaking_too_fast")
            elif wpm < self.THRESHOLDS["speaking_pace_wpm"]["slow"]:
                triggered.append("speaking_too_slow")

        return triggered

    def generate_recommendations(self, features: Dict[str, float],
                                  predicted_score: Optional[float] = None,
                                  question: Optional[str] = None,
                                  response_text: Optional[str] = None,
                                  session_type: str = "General Assessment",
                                  grammar_score: Optional[int] = None) -> Dict[str, Any]:
        """
        Generate a full recommendation report based on measured features.

        Args:
            features: Dict of measured acoustic/NLP feature values.
            predicted_score: Optional ML-predicted final_score for context.
            question: Question or prompt answered by the candidate.
            response_text: Transcribed voice or written answer text.
            session_type: Type of practice ("Voice Assessment", "Text Assessment", "Interview Practice").
            grammar_score: Optional grammar quality score.

        Returns:
            Dict with strengths, weaknesses, recommendations, and overall assessment.
        """
        triggered = self.analyze_features(features)

        recommendations = []
        for key in triggered:
            rec = self.RECOMMENDATIONS.get(key, {})
            recommendations.append({
                "key": key,
                **rec
            })

        # Sort by severity (high > medium > low)
        severity_order = {"high": 0, "medium": 1, "low": 2}
        recommendations.sort(key=lambda r: severity_order.get(r.get("severity", "low"), 3))

        # Identify strengths (features that are in good range)
        strengths = []
        if features.get("clarity_index", 0) >= self.THRESHOLDS["clarity_index"]["medium"]:
            strengths.append("Good vocal clarity — your speech is clear and easy to understand.")
        if features.get("energy", 0) >= self.THRESHOLDS["energy"]["medium"]:
            strengths.append("Strong voice projection — confident and audible delivery.")
        if features.get("noise_level", 1) <= self.THRESHOLDS["noise_level"]["medium"]:
            strengths.append("Clean recording environment — low background noise.")
        if features.get("completeness", 0) >= self.THRESHOLDS["completeness"]["medium"]:
            strengths.append("Complete responses — good coverage of the question.")
        if features.get("filler_word_ratio", 1) <= self.THRESHOLDS["filler_word_ratio"]["medium"]:
            strengths.append("Low filler word usage — fluent and confident delivery.")
        if features.get("vocabulary_diversity", 0) >= self.THRESHOLDS["vocabulary_diversity"]["medium"]:
            strengths.append("Rich vocabulary — diverse and professional word choices.")
        if features.get("star_score", 0) >= self.THRESHOLDS["star_score"]["medium"]:
            strengths.append("Good STAR structure — well-organized interview response.")

        # Overall assessment
        num_issues = len(triggered)
        if num_issues == 0:
            overall = "Excellent — no significant areas for improvement detected."
            level = "advanced"
        elif num_issues <= 2:
            overall = "Good — minor areas for improvement identified."
            level = "intermediate"
        elif num_issues <= 4:
            overall = "Fair — several areas need attention and practice."
            level = "developing"
        else:
            overall = "Needs significant improvement — focus on high-severity items first."
            level = "beginner"

        report = {
            "timestamp": datetime.now().isoformat(),
            "predicted_score": round(predicted_score, 4) if predicted_score is not None else None,
            "session_type": session_type,
            "question": question,
            "response_text": response_text,
            "grammar_score": grammar_score,
            "overall_assessment": overall,
            "proficiency_level": level,
            "strengths": strengths,
            "num_issues_found": num_issues,
            "recommendations": recommendations,
            "feature_values_analyzed": {k: round(v, 4) if isinstance(v, float) else v
                                        for k, v in features.items()}
        }

        return report

    def save_student_progress(self, student_id: str, report: Dict[str, Any]):
        """Save a student's assessment report to their progress history."""
        if not self.storage_dir:
            return

        student_file = self.storage_dir / f"{student_id}_history.json"

        history = []
        if student_file.exists():
            with open(student_file, "r") as f:
                history = json.load(f)

        history.append(report)

        with open(student_file, "w") as f:
            json.dump(history, f, indent=2)

    def load_student_history(self, student_id: str) -> List[Dict[str, Any]]:
        """Load a student's assessment history."""
        if not self.storage_dir:
            return []

        student_file = self.storage_dir / f"{student_id}_history.json"
        if not student_file.exists():
            return []

        with open(student_file, "r") as f:
            return json.load(f)

    def get_latest_session(self, student_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve the most recent assessment session for a student."""
        history = self.load_student_history(student_id)
        if history and len(history) > 0:
            return history[-1]
        return None

    def get_progress_summary(self, student_id: str) -> Dict[str, Any]:
        """Generate a progress summary from student history."""
        history = self.load_student_history(student_id)

        if not history:
            return {"student_id": student_id, "sessions": 0, "message": "No assessment history found."}

        scores = [h.get("predicted_score") for h in history if h.get("predicted_score") is not None]
        issue_counts = [h.get("num_issues_found", 0) for h in history]

        summary = {
            "student_id": student_id,
            "sessions": len(history),
            "first_session": history[0].get("timestamp"),
            "latest_session": history[-1].get("timestamp"),
            "latest_level": history[-1].get("proficiency_level"),
            "score_trend": scores,
            "issue_trend": issue_counts,
        }

        if len(scores) >= 2:
            summary["score_improvement"] = round(scores[-1] - scores[0], 4)
            summary["improving"] = scores[-1] > scores[0]

        # Persistent weaknesses (appeared in >50% of sessions)
        all_keys = []
        for h in history:
            for rec in h.get("recommendations", []):
                all_keys.append(rec.get("key"))

        from collections import Counter
        key_counts = Counter(all_keys)
        persistent = [k for k, c in key_counts.items() if c / len(history) > 0.5]
        summary["persistent_weaknesses"] = persistent

        return summary

    def save_student_profile(self, student_id: str, profile: Dict[str, Any]):
        """Save a student's personal registration profile."""
        if not self.storage_dir:
            return
        profile_file = self.storage_dir / f"{student_id}_profile.json"
        with open(profile_file, "w") as f:
            json.dump(profile, f, indent=2)

    def load_student_profile(self, student_id: str) -> Optional[Dict[str, Any]]:
        """Load a student's personal profile if it exists."""
        if not self.storage_dir:
            return None
        profile_file = self.storage_dir / f"{student_id}_profile.json"
        if profile_file.exists():
            with open(profile_file, "r") as f:
                return json.load(f)
        return None

    def list_all_students(self) -> List[Dict[str, Any]]:
        """List all registered student profiles."""
        if not self.storage_dir:
            return []
        students = []
        for p_file in self.storage_dir.glob("*_profile.json"):
            try:
                with open(p_file, "r") as f:
                    students.append(json.load(f))
            except Exception:
                pass
        return students


# Interview Question Bank
INTERVIEW_QUESTIONS = {
    "introduction": [
        {
            "id": "I1",
            "question": "Tell me about yourself and walk me through your background.",
            "category": "Self Introduction",
            "expected_structure": "Present-Past-Future (Current Role/Studies, Key Experiences, Future Goals)",
            "time_limit_sec": 90
        },
        {
            "id": "I2",
            "question": "Why are you interested in this position and what makes you a great fit?",
            "category": "Motivation & Alignment",
            "expected_structure": "Company/Role Interest, Relevant Strengths, Value Proposition",
            "time_limit_sec": 90
        },
        {
            "id": "I3",
            "question": "What are your greatest professional strengths and an area you are actively working to improve?",
            "category": "Strengths & Self-Awareness",
            "expected_structure": "Core Strengths with Concrete Evidence + Honest Growth Area",
            "time_limit_sec": 90
        },
        {
            "id": "I4",
            "question": "Where do you see yourself professionally in the next 3 to 5 years?",
            "category": "Career Vision",
            "expected_structure": "Skill Mastery, Leadership Aspirations, Industry Impact",
            "time_limit_sec": 75
        }
    ],
    "behavioral": [
        {
            "id": "B1",
            "question": "Tell me about a time you faced a challenging situation at work/school. How did you handle it?",
            "category": "Problem Solving",
            "expected_structure": "STAR",
            "time_limit_sec": 120
        },
        {
            "id": "B2",
            "question": "Describe a situation where you had to work as part of a team. What was your role?",
            "category": "Teamwork",
            "expected_structure": "STAR",
            "time_limit_sec": 120
        },
        {
            "id": "B3",
            "question": "Give an example of when you showed leadership or took initiative.",
            "category": "Leadership",
            "expected_structure": "STAR",
            "time_limit_sec": 120
        },
        {
            "id": "B4",
            "question": "Tell me about a time you had to deal with a difficult person. How did you manage the situation?",
            "category": "Conflict Resolution",
            "expected_structure": "STAR",
            "time_limit_sec": 120
        },
        {
            "id": "B5",
            "question": "Describe a time you failed at something. What did you learn from it?",
            "category": "Self-Awareness",
            "expected_structure": "STAR",
            "time_limit_sec": 120
        }
    ],
    "technical": [
        {
            "id": "T1",
            "question": "Explain a complex technical concept to a non-technical audience.",
            "category": "Communication",
            "expected_structure": "explanation",
            "time_limit_sec": 90
        },
        {
            "id": "T2",
            "question": "Walk me through your approach to debugging a difficult problem.",
            "category": "Problem Solving",
            "expected_structure": "process",
            "time_limit_sec": 120
        },
        {
            "id": "T3",
            "question": "What is the most interesting project you have worked on? Describe the technical challenges.",
            "category": "Experience",
            "expected_structure": "STAR",
            "time_limit_sec": 120
        }
    ],
    "situational": [
        {
            "id": "S1",
            "question": "If you had conflicting deadlines from two managers, how would you prioritize?",
            "category": "Prioritization",
            "expected_structure": "reasoning",
            "time_limit_sec": 90
        },
        {
            "id": "S2",
            "question": "How would you handle receiving negative feedback on your work?",
            "category": "Adaptability",
            "expected_structure": "reasoning",
            "time_limit_sec": 90
        },
        {
            "id": "S3",
            "question": "If you noticed a colleague struggling with their workload, what would you do?",
            "category": "Teamwork",
            "expected_structure": "reasoning",
            "time_limit_sec": 90
        },
        {
            "id": "S4",
            "question": "Imagine you are leading a project and a key team member leaves. How do you handle it?",
            "category": "Leadership",
            "expected_structure": "reasoning",
            "time_limit_sec": 120
        }
    ]
}


if __name__ == "__main__":
    # Demo: analyze sample features
    engine = RecommendationEngine()

    sample_features = {
        "noise_level": 0.75,
        "energy": 0.25,
        "clarity_index": 0.20,
        "pitch": 150.0,
        "duration_sec": 2.5,
        "completeness": 0.45,
        "filler_word_ratio": 0.12,
        "vocabulary_diversity": 0.28,
        "star_score": 0.0,
        "speaking_pace_wpm": 85,
    }

    report = engine.generate_recommendations(sample_features, predicted_score=2.1)
    print(json.dumps(report, indent=2))
