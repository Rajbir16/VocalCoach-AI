# Section 7: Feature Engineering & Rationale

Implemented in `src/features/feature_pipeline.py`:
1. **Signal-to-Noise Ratio Proxy (`snr_proxy`)**: $rac{	ext{energy}}{	ext{noise\_level} + \epsilon}$
2. **Vocal Clarity Index (`clarity_index`)**: $	ext{energy} 	imes (1.0 - 	ext{noise\_level})$
3. **Pitch-to-Energy Dynamics (`pitch_energy_ratio`)**: $rac{	ext{pitch}}{100 	imes 	ext{energy} + \epsilon}$
4. **MFCC Timbral Spread (`mfcc_spread`)**: $rac{	ext{mfcc\_std}}{	ext{mfcc\_mean} + \epsilon}$
5. **Cadence Proxy (`pace_proxy`)**: $rac{	ext{duration\_sec}}{\max(	ext{completeness}, 0.5)}$
