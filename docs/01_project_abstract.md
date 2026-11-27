# Section 1: Project Abstract & Overview
**Course:** INT395 Capstone Project  
**System:** VocalCoach AI — AI-Powered Personalized Communication & Interview Coach

### Abstract
Verbal communication proficiency and structured interview articulation are fundamental competencies required for higher education graduates entering competitive global employment markets. However, traditional human-conducted communication coaching suffers from severe scalability bottlenecks, high financial costs, and subjectivity in scoring.

**VocalCoach AI** introduces an end-to-end, reproducible, explainable machine learning system that automates the quantitative evaluation of spoken English and interview answers:
1. **Acoustic Signal Processing**: Ingests raw audio recordings (16 kHz PCM) to extract physical acoustic descriptors, including Root-Mean-Square (RMS) energy, fundamental frequency ($F_0$ pitch) autocorrelation, spectral centroid, speaking duration, and silence ratios.
2. **Feature Engineering**: Derives domain-grounded composite indicators: Vocal Clarity Index, Signal-to-Noise Ratio proxy, and Pitch-to-Energy dynamics.
3. **Leakage-Free Supervised Modeling**: Formulates communication scoring as a dual ML problem: primary regression for continuous proficiency ($R^2 = 0.9657$, $	ext{MAE} = 0.0608$) and secondary classification for fluency banding (Accuracy = $98.30\%$). Splits strictly isolate speakers via `GroupKFold` across 250 individual participants.
4. **Explainable AI (XAI)**: Leverages `shap.TreeExplainer` to demystify tree ensemble decisions, identifying vocal clarity index as contributing 77.67% of predictive importance.
5. **Deterministic Coaching**: Implements an auditable, rule-based recommendation engine that maps acoustic and NLP disfluencies to tailored practice routines without black-box hallucination.
6. **Full-Featured Interface**: Deployed as a 10-page interactive Streamlit application supporting voice uploads, live DSP extraction, text tokenization, question bank drills, and longitudinal progress tracking.
