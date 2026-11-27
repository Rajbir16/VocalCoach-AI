# Section 5: Data Cleaning & Preprocessing Pipeline

Implemented in `src/data/prepare_master_dataset.py`:
- Loaded raw metadata and validated against all physical audio files.
- Verified that target label `final_score` equals `(accuracy + fluency + prosodic) / 3.0` with maximum discrepancy $\le 0.0033$.
- Flagged native transcripts as `[NO_NATIVE_TRANSCRIPT]` with `transcript_source = 'not_provided'` to ensure no synthetic text is fabricated.
- Preserved disfluencies in NLP tokenizers (`um`, `uh`, `like`, `you know`) to enable accurate speech pattern analysis.
- Generated clean master dataset: `data/processed/master_spoken_english.csv` (5,245 rows × 26 columns).
