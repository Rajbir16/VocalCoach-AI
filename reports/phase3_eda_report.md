# Phase 3: Exploratory Data Analysis (EDA) Report
**Project Title**: AI-Powered Personalized Communication & Interview Coach  
**Course Code**: INT395 University Project  
**Date**: November 2026  
**Status**: Completed, Verified & Visualized  

---

## 1. Executive Summary & Key Dataset Statistics

The Exploratory Data Analysis was performed on the verified master dataset (`data/processed/master_spoken_english.csv`).

```
=== CORE METRICS SUMMARY ===
Total Recordings:        5,245
Total Transcripts:       0 Native (Flagged [NO_NATIVE_TRANSCRIPT])
Total Unique Speakers:   250
Paired Audio Records:    5,245
Missing Values:          0 (100% complete)
Duplicate Records:       0
Audio Duration:          Mean: 4.10s, Median: 3.58s, Range: 1.59s - 20.41s
Proficiency Score:       Mean: 6.89, Std: 0.59, Range: 5.67 - 8.67
```

---

## 2. Target Label Distributions & Imbalance Analysis

![Target Distributions](file:///c:/Users/rauna/OneDrive/Desktop/int%20395pro2/reports/figures/01_target_distributions.png)

### Observations:
1. **`final_score` (Overall Communication Proficiency)**:
   - Displays a bell-shaped, quasi-normal distribution centered at **6.89** with a standard deviation of **0.59**.
   - Spans 10 discrete composite levels from **5.67** to **8.67**.
   - The central quartile (IQR: 6.33 to 7.33) encompasses over 71% of all evaluated recordings. Scores above 8.0 are relatively rare (only 279 responses, ~5.3%), indicating strict high-proficiency criteria.
2. **`accuracy` (Pronunciation Quality)**:
   - Ranges between 5 and 8 with a strong mode at score **6** ($N=2,481, 47.3\%$) and score **5** ($N=1,671, 31.9\%$). Very few utterances achieve score **8** ($N=21, 0.4\%$).
3. **`fluency` (Speech Continuity & Rate)**:
   - Ranges from 4 to 8. The distribution peaks at score **5** ($N=1,859, 35.4\%$) and score **4** ($N=1,479, 28.2\%$). Top-tier fluency (score 7-8) comprises only 9.9% of responses, confirming that hesitation and non-native speech disfluencies are well-represented in the corpus.
4. **`prosodic` (Rhythm, Pitch Modulation & Intonation)**:
   - Highly skewed towards ceiling scores: score **10** ($N=3,390, 64.6\%$), score **9** ($N=1,505, 28.7\%$), and score **8** ($N=350, 6.7\%$).
5. **`completeness` (Prompt Utterance Ratio)**:
   - Uniformly dispersed between **0.85** and **1.00** (mean: 0.925), indicating that speakers generally uttered the vast majority of target phrases without major omissions.

---

## 3. Audio Duration Analysis

![Audio Duration](file:///c:/Users/rauna/OneDrive/Desktop/int%20395pro2/reports/figures/02_audio_duration_distribution.png)

### Observations:
1. **Duration Profile**:
   - The recording durations follow a positive, right-skewed distribution with a sharp mode between **2.5s and 4.0s**.
   - **Minimum**: 1.59 seconds | **Median**: 3.58 seconds | **Mean**: 4.10 seconds | **95th Percentile**: 7.68 seconds | **Maximum**: 20.41 seconds.
2. **Pedagogical Relevance**:
   - Utterances under 3 seconds typically correspond to prompt phrases, short answers, or individual sentences.
   - Recordings extending beyond 8 seconds represent extended paragraphs or compound interview responses.
   - No zero-duration or corrupted clips exist, verifying that all audio files are suitable for downstream feature extraction.

---

## 4. Acoustic Feature Distributions

![Acoustic Features](file:///c:/Users/rauna/OneDrive/Desktop/int%20395pro2/reports/figures/03_acoustic_feature_distributions.png)

### Observations:
1. **`energy` (RMS Energy)**: Symmetrically distributed around a mean of **0.67** (Range: 0.55 - 0.80). Higher energy generally corresponds to clearer voice projection.
2. **`pitch` (Fundamental Frequency Proxy)**: Centered around **219.8 Hz** (Range: 180 - 259 Hz). This reflects typical human speech ranges, capturing both male and female pitch profiles.
3. **`noise_level` (Environmental Background Noise)**: Uniformly spans **0.05** (quiet room) to **0.35** (noisy environment). This variability is crucial for training noise-robust scoring models.
4. **`mfcc_mean` & `mfcc_std`**: Mean MFCC coefficients average **0.552** (std: 0.058), capturing overall vocal tract timbre and spectral envelope characteristics.

---

## 5. Correlation Analysis: Acoustics vs. Evaluation Targets

![Correlation Heatmap](file:///c:/Users/rauna/OneDrive/Desktop/int%20395pro2/reports/figures/04_correlation_heatmap.png)

### Quantitative Pearson Correlation Table with `final_score`:

| Variable | Correlation ($r$) | Direction & Significance |
|---|---|---|
| `fluency` | **+0.874** | Strong Positive (Direct constituent of final score) |
| `accuracy` | **+0.740** | Strong Positive (Direct constituent of final score) |
| `noise_level` | **-0.690** | **Strong Negative (Primary acoustic predictor)** |
| `prosodic` | **+0.650** | Moderate Positive (Direct constituent of final score) |
| `energy` | **+0.548** | **Moderate Positive (Significant acoustic predictor)** |
| `mfcc_mean` | **+0.288** | Weak-Moderate Positive (Spectral clarity) |
| `pitch` | **+0.236** | Weak Positive |
| `duration_sec` | **-0.024** | Negligible linear correlation |
| `completeness` | **+0.001** | Negligible linear correlation |
| `age` | **-0.001** | Negligible linear correlation |

### Critical Analytical Insights:
- **Acoustic Predictors**: Environmental background noise (`noise_level`: $r = -0.690$) and vocal signal energy (`energy`: $r = +0.548$) exhibit the strongest predictive relationships with communication proficiency. High ambient noise degraded pronunciation clarity and automated scoring.
- **Fairness & Non-Discrimination**: Demographic variables (`age`: $r = -0.001$, `gender`: minimal variance) show virtually zero correlation with student scores. This is highly desirable for an academic assessment system, ensuring the machine learning model does not inherit demographic bias.

---

## 6. Speaker Distribution & Utterance Grouping

![Speaker Distribution](file:///c:/Users/rauna/OneDrive/Desktop/int%20395pro2/reports/figures/05_speaker_distribution.png)

### Observations:
- **Total Unique Speakers**: Exactly 250 (`SPK001` through `SPK250`).
- **Utterances per Speaker**: Minimum = 9, Maximum = 35, Mean = **20.98**, Median = **21.0**.
- **Implication for Data Splitting**: Because every speaker contributed an average of 21 responses, a standard random train/test split would cause severe **speaker leakage** (the model would memorize speaker voice idiosyncrasies rather than learning generalizable communication skills). A **GroupKFold / GroupShuffleSplit by `speaker_id`** is mandatory.

---

## 7. Environmental & Device Impact

![Environment and Device](file:///c:/Users/rauna/OneDrive/Desktop/int%20395pro2/reports/figures/06_environment_and_device_impact.png)

### Observations:
1. **Recording Environment**:
   - Scores across `lab` (mean: 6.94) and `classroom` (mean: 6.91) are slightly higher than `home` (mean: 6.87) and `outdoor` (mean: 6.82).
   - Outdoor settings exhibit the highest score variance due to uncontrolled acoustic disturbances.
2. **Device Type**:
   - `iot_mic` and `mobile` exhibit virtually identical median scores (~7.00), demonstrating consistent input normalization across edge microphones and smartphones.

