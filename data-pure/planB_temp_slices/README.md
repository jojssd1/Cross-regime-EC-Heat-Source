# Plan B temperature slices

The compressed archive `planB_temp_slices.npz` contains the requested 4 M4-v2 Holdout-14 cases sampled at approximately 80% of the 1000 µm scan. Each case has `<case_id>__T_xz`, `<case_id>__T_yz`, and `<case_id>__meta`, plus the selected maximum-depth x coordinate/index and actual sample fraction/time. Global `x_um`, `y_um`, and `z_um` coordinate arrays are included.

- `T_xz`: float32 `(280, 80)` array with axes `(x_scan, z)`. `z` is ordered bottom-to-top, so `z=-1` is the top cell center. The half-domain's nearest cell-center temperature is used as the symmetry-plane (`y=0`) value.
- `T_yz`: float32 `(79, 80)` full-width symmetric cross-section at the x index with the deepest cell at/above 1878.15 K in the 80% snapshot. The solver stores cell-centered y samples at ±2.5, ±7.5, …, ±197.5 µm. To provide the requested `2*Ny-1` rows on a centered 5 µm grid, this field is linearly resampled to `y=-195, -190, …, 195 µm`; the coordinates are saved as `y_um`.
- `<case_id>__meta`: float64 vector in this exact order: `[dx_um, dy_um, dz_um, x_laser_um, T_max_K, T_surf_max_K, W_pred_um, D_pred_um]`. The two temperature maxima are maxima over the full scan; the W/D values are the supplied M4-v2 predictions.
- `z_top_is_last=1` confirms the last z row is at the top. Temperature units are K.

The field at 80% is a **transient scan snapshot**. This single-time-point export does not independently establish steady-state convergence. The selected YZ x coordinate is determined directly from the snapshot's solidus-threshold mask.

All four GPU runs succeeded on the RTX 3090. Summed per-run wall time was 6.17 s. Solver settings and card hashes are recorded in `planB_temp_slices_metadata.json`; `warp_solver.py` and material cards were not modified.
