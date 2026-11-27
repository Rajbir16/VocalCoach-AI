# Phase 9: Personalized Recommendation Engine Report
**INT395 University Project — AI-Powered Personalized Communication & Interview Coach**

---

## 1. System Architecture & Methodology

The Personalized Recommendation Engine (`src/recommendations/recommendation_engine.py`) is designed with a strict architectural boundary:
- **ML Models (Phases 6–8)**: Predict quantitative proficiency scores (`final_score` regression) and fluency classification (`fluency` classes) from acoustic features.
- **Recommendation Engine (Phase 9)**: A **deterministic, rule-based expert system** that interprets measured feature vectors against empirical thresholds established during Exploratory Data Analysis (Phase 3). It translates weaknesses into concrete coaching advice and practice drills.

> **Academic Rigor Note**: Machine learning models should predict what is measurable; actionable pedagogical feedback must follow clear, auditable rules rather than opaque generative heuristics.

---

## 2. Rule Triggers & Thresholds

Thresholds were calibrated using distribution quartiles from `data/processed/master_spoken_english.csv`:

| Feature | Trigger Condition | Pedagogical Category | Severity | Actionable Prescription |
|---|---|---|:---:|---|
| `noise_level` | `> 0.60` | Recording Environment | **High** | Environment acoustic optimization, directional mic |
| `clarity_index` | `< 0.25` | Vocal Clarity & Articulation | **High** | Consonant articulation drills, tongue twisters |
| `energy` | `< 0.30` | Voice Projection | Medium | Diaphragmatic breathing, projection exercises |
| `completeness` | `< 0.50` | Response Completeness | Medium | Signposting structure, structured conclusions |
| `filler_word_ratio` | `> 0.08` | Fluency & Disfluency | Medium | Strategic pausing, filler elimination drills |
| `vocabulary_diversity` | `< 0.30` | Lexical Richness | Low | Synonym expansion, industry vocabulary drills |
| `star_score` | `< 0.25` | Interview Response Structure | Medium | STAR (Situation-Task-Action-Result) framework |
| `speaking_pace_wpm` | `< 100` or `> 180` | Delivery Cadence | Medium | Metronome pacing drills (target: 130–160 WPM) |

---

## 3. Student Progress Profile Storage

The engine supports multi-session student performance tracking:
- **Storage**: JSON-backed local profiles in `data/metadata/students/{student_id}_history.json`.
- **Metrics Tracked**:
  - Longitudinal score trajectories across practice sessions.
  - Frequency of recurring weaknesses.
  - Quantified delta improvement from first session to latest session.
  - Categorization into proficiency tiers (`beginner`, `developing`, `intermediate`, `advanced`).

---

## 4. Curated Interview Practice Bank

Included in the engine is a 3-tier question bank:
1. **Behavioral Questions (5)**: Evaluated using the STAR methodology (Situation, Task, Action, Result).
2. **Technical Communication Questions (3)**: Evaluated on clarity of technical abstraction and process explanation.
3. **Situational Judgment Questions (4)**: Evaluated on reasoning, prioritization, and teamwork clarity.
