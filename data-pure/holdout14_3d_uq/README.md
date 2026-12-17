# Holdout-14 3D / FVM-Jacobian batch

## Files

- `holdout14_3d_length_GR_m2_vs_m4v2.csv`: 28 runs (14 Holdout-14 cases × M2/M4-v2).
- `holdout14_m4v2_fvm_jacobian_uq.csv`: 56 M4-v2 one-sided perturbation runs (14 × eta, chi, H, kappa_v).
- `holdout14_m4v2_fvm_jacobian_uq_summary.csv`: one row per case with a local linear W/D uncertainty estimate.
- `run_metadata.json`: solver/material provenance, exact extraction and UQ assumptions, row counts and timings.
- `run_holdout14_3d_uq.py`, `inputs/`: reproducibility runner and the input files extracted from the supplied ZIP.

## Frozen solve settings

Warp 1.19.0 on RTX 3090; 5.0 um cells, 1.0 us macro step × 8 substeps; 1400 × 200 × 400 um half-y domain; solidus 1878.15 K and liquidus 1928.15 K; measured 1/e² radius 28.9025 um; `taper_power=1.5`; production `janaf_nasa` evaporation card. The production loader verified the active material-card hashes. The original `warp_solver.py` and material cards were not edited.

## 3D metric definition and limitation

The solver's array order is `(x_scan, y_half, z)` with the top surface at the largest z index. The supplied 3D extractor was called on two full-field transient snapshots at about 40% and 60% scan progress. The half-y field was mirrored before extraction so the reported 3D width is full width and the centerline y-gradient is symmetric. The CSV reports the mean of these two snapshots and the pairwise change in liquid length and median G.

These are mid-track transient diagnostics, **not a validated steady-state field**. Pairwise relative changes have median 23.46% for `L_liq` (maximum 35.18%) and median 48.05% for `G_median` (maximum 56.45%). Therefore the length/solidification fields should not be presented as converged steady-state values; use them as exploratory comparisons or rerun with a defined moving-frame/steady-state protocol before manuscript claims.

`W_pred_um`, `D_pred_um`, and `errProf_pct` retain the Stage-34 convention: solidus-threshold temporal peak cross-sections at 505, 605, and 705 um, selecting the section with maximum depth. `T_max_K` and `T_surf_max_K` are maxima observed during the complete scan. `R` uses the supplied template's moving-source relation, `R = V |dT/dx| / G`; `Tdot = G R` is reported as a positive magnitude.

## Jacobian and uncertainty

`dW_dtheta` and `dD_dtheta` are forward differences `(perturbed - M4-v2 baseline) / delta_value`, in um per native parameter unit. `eta_base`, `chi_base`, `H_um_base`, and `kappa_v_base` are the original values; the unsuffixed parameter columns are the perturbed values. `errProf_pert_pct` uses the measured Holdout-14 `p,q` contour parameters.

The supplied GP table contains marginal 95% intervals but no joint covariance. The exported W/D uncertainty summary converts each interval width to an approximate standard deviation with `(hi-lo)/3.92`, then propagates the four local sensitivities as an independent diagonal covariance approximation. Its labels `uq95_*_indep_*` are therefore **approximate under the independence assumption**, not a validated joint 95% interval.

## Run accounting

All 84 requested forward runs completed successfully; no FVM failures. The sum of per-run wall timers was 47.65 s for Task A and 94.74 s for Task B, 142.38 s total. These sums include each run's setup and post-processing time; see `run_metadata.json` for the precise accounting.
