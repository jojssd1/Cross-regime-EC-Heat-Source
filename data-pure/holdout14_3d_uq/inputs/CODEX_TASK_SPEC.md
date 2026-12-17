# Codex Local GPU Task Spec: Holdout-14 3D Consistency & FVM-Jacobian UQ

## Objective
Run two lightweight forward FVM batches on the local RTX 3090 using the **exact Frozen V2-Final 5 um FVM solver** (`T_solidus = 1878.15 K`, `T_liquidus = 1928.15 K`, `r_0 = 28.9025 um`, `tc4_evaporation_extrapolated_8000K.json`) and save two clean CSVs for manuscript integration.

---

## Task A: 28 Runs — 3D Melt-Pool Length (L) & Solidification (G, R, Tdot) Consistency (`M2` vs `M4-v2`)
1. Read `holdout14_m2_m4v2_inputs.csv` (28 rows: 14 cases x 2 models `M2_ridge_aligned_gp` and `M4v2_residual_e2e_physics_map`).
2. Run each row through the forward 3D FVM solver (`~0.9-2.2 s/run`, total `< 1 min`).
3. Extract from the steady-state 3D temperature field using `extract_3d_meltpool_metrics(...)` in `postprocess_3d_fields_template.py` (adapt `scan_axis` / `depth_axis` to match your solver's grid convention):
   - `L_liq_um` (`T >= 1928.15 K`), `L_sol_um` (`T >= 1878.15 K`), `W_pred_um`, `D_pred_um`, `L_over_W`
   - Solidification tail (`T ~ 1928.15 K`, trailing edge): `G_median_K_m`, `G_p10_K_m`, `G_p90_K_m`, `R_median_m_s`, `Tdot_median_K_s`, `Tdot_p10_K_s`, `Tdot_p90_K_s`
4. Save to **`holdout14_3d_length_GR_m2_vs_m4v2.csv`** (keep `model, case_id, P_W, V_mm_s, regime` + all extracted columns).

---

## Task B: 56 Runs — Local FVM Sensitivity Jacobian for Exact `M4-v2` 95% UQ
1. Call `build_m4v2_perturbation_table("holdout14_m2_m4v2_inputs.csv")` in `postprocess_3d_fields_template.py` to generate the 56 perturbed runs (`14 cases x 4 params`: `+2% eta`, `+0.02 chi`, `+3% H_um`, `+3% kappa_v`).
2. Run all 56 forward FVM cases (`~1.5 min` total) and record `W_pert_um`, `D_pert_um`, `errProf_pert_pct`.
3. Compute finite-difference sensitivities `dW_dtheta = (W_pert_um - W_base_um) / delta_value` and `dD_dtheta = (D_pert_um - D_base_um) / delta_value`.
4. Save all 56 rows (plus `dW_dtheta`, `dD_dtheta`) to **`holdout14_m4v2_fvm_jacobian_uq.csv`**.

---

## Files Included in This Zip
- `CODEX_TASK_SPEC.md` (this file)
- `holdout14_m2_m4v2_inputs.csv` (exact 28 parameter sets for `M2` and `M4-v2`)
- `holdout14_m4v2_gp_95ci.csv` (GP posterior 95% CIs for `M4-v2` parameters)
- `postprocess_3d_fields_template.py` (3D `L, G, R, Tdot` extractor & 56-run perturbation builder)
