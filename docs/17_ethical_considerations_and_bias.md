# Section 17: Ethical Considerations, Fairness & Bias

1. **Acoustic Features are Not Psychological Traits**: Pitch and energy are treated strictly as physical waveform measurements, not personality indices.
2. **Fairness across Demographics**: Demographic features (`gender`, `age`) were audited and demonstrated minimal attribution in SHAP beeswarm plots (< 0.1%).
3. **No Fabricated Transcripts**: Missing native transcripts are explicitly flagged as `[NO_NATIVE_TRANSCRIPT]`.
