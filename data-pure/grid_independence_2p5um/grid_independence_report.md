# Stage 35: 5.0 um vs. 2.5 um Spatial Grid-Independence Verification

- **Total Wall Time**: `150.22 s` (4 cases x 2 grids on identical `1400 x 200 x 400 um` domain).
- **CFL Refinement**: `dx: 5.0 -> 2.5 um` (`8x` cells), `dt_us -> dt_us/2`, `substeps -> 2*substeps` (`4x` finer diffusion substep).

| Case | Regime (Split) | $D_{\text{exp}}$ (um) | $W_{5.0}$ / $W_{2.5}$ ($\Delta W$) | $D_{5.0}$ / $D_{2.5}$ ($\Delta D$) | Contour 5 vs 2.5 L1 | Prof vs Exp (5.0 / 2.5) | $\Delta T_{\text{surf}}$ (K) | Time 5.0 / 2.5 (Speedup) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `P100_V3500` | `shallow_conduction` (CV-47) | 14.06 | 53.19 / 53.24 (-0.05 um, -0.10%) | 14.54 / 14.77 (-0.23 um, -1.57%) | 3.92% | 9.43% / 13.90% | +49.7 K | 0.98s / 28.23s (28.7x) |
| `P150_V3200` | `shallow_conduction` (Holdout-14) | 26.85 | 75.31 / 75.19 (+0.12 um, +0.16%) | 26.43 / 26.56 (-0.12 um, -0.46%) | 2.49% | 3.53% / 2.52% | +0.6 K | 1.16s / 32.43s (28.0x) |
| `P400_V2900` | `deep_transition` (Holdout-14) | 68.95 | 109.67 / 109.97 (-0.29 um, -0.27%) | 70.62 / 70.54 (+0.08 um, +0.11%) | 0.68% | 5.77% / 6.49% | -5.4 K | 1.39s / 39.65s (28.5x) |
| `P500_V2600` | `deep_transition` (CV-47) | 110.54 | 126.90 / 127.39 (-0.49 um, -0.39%) | 104.78 / 104.94 (-0.16 um, -0.15%) | 0.41% | 5.51% / 5.39% | -7.4 K | 1.56s / 44.40s (28.6x) |
