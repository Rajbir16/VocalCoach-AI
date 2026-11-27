"""
Generates notebooks/09_recommendations.ipynb
INT395 University Project
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import nbformat as nbf
import config

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    cells = [
        nbf.v4.new_markdown_cell("""# Phase 9: Personalized Recommendation Engine
**INT395 University Project: AI-Powered Personalized Communication & Interview Coach**

This notebook demonstrates the deterministic, rule-based recommendation system that converts speech and text features into targeted communication improvement drills.
"""),
        nbf.v4.new_code_cell("""import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import json
from src.recommendations.recommendation_engine import RecommendationEngine, INTERVIEW_QUESTIONS
"""),
        nbf.v4.new_markdown_cell("""## 1. Initialize Recommendation Engine"""),
        nbf.v4.new_code_cell("""engine = RecommendationEngine(storage_dir="../data/metadata/students")
print("Thresholds configured:")
print(json.dumps(engine.THRESHOLDS, indent=2))
"""),
        nbf.v4.new_markdown_cell("""## 2. Generate Recommendations for a Candidate Response"""),
        nbf.v4.new_code_cell("""sample_candidate_features = {
    "noise_level": 0.65,
    "energy": 0.28,
    "clarity_index": 0.22,
    "pitch": 140.0,
    "duration_sec": 3.2,
    "completeness": 0.55,
    "filler_word_ratio": 0.09,
    "vocabulary_diversity": 0.32,
    "star_score": 0.25,
    "speaking_pace_wpm": 95
}

report = engine.generate_recommendations(sample_candidate_features, predicted_score=5.8)
print(f"Overall Assessment: {report['overall_assessment']}")
print(f"Proficiency Level:  {report['proficiency_level']}")
print(f"Number of Actionable Areas: {report['num_issues_found']}")
print("\\nTop Actionable Advice:")
for rec in report["recommendations"]:
    print(f"\\n[{rec['severity'].upper()}] {rec['category']}")
    print(f"Finding: {rec['finding']}")
    print(f"Recommended Exercise: {rec['exercise']}")
"""),
        nbf.v4.new_markdown_cell("""## 3. Interview Question Bank"""),
        nbf.v4.new_code_cell("""print("Available Interview Practice Categories:")
for cat, questions in INTERVIEW_QUESTIONS.items():
    print(f"\\nCategory: {cat.upper()} ({len(questions)} questions)")
    for q in questions[:2]:
        print(f"  [{q['id']}] ({q['category']}) {q['question']}")
""")
    ]
    
    nb["cells"] = cells
    out_path = config.BASE_DIR / "notebooks" / "09_recommendations.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created notebook: {out_path}")

if __name__ == "__main__":
    create_notebook()
