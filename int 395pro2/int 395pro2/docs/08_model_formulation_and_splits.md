# Section 8: Problem Formulation & Speaker Isolation

To avoid speaker voice memorization:
- **GroupShuffleSplit Partitioning**: Grouped strictly on `speaker_id`
- **Train Set**: 3,706 samples (174 speakers, 70.7%)
- **Validation Set**: 776 samples (38 speakers, 14.8%)
- **Test Set**: 763 samples (38 speakers, 14.5%)
- **Overlap**: Verified 0 speaker overlap between all three partitions.
- **Anti-Leakage Guardrail**: `accuracy`, `fluency`, `prosodic`, and `completeness` were completely excluded from regressor input features.
