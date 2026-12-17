# Codex Local GPU Task: Export 2D Temperature Slices for Plan B (4 Cases)

## Goal
Run `M4v2_residual_e2e_physics_map` for the 4 selected `Holdout-14` cases in `planB_4cases_inputs.csv`:
1. `P100_V2000` (shallow conduction)
2. `P200_V2600` (upper conduction)
3. `P250_V2600` (transition onset)
4. `P350_V2300` (deep transition)

Using the exact Frozen V2-Final 5 um FVM solver (`warp_solver.py`, `1400 x 200 x 400 um` half-y domain, `r_0 = 28.9025 um`, `T_solidus = 1878.15 K`, `T_liquidus = 1928.15 K`).

## What to Extract & Save
Sample the 3D temperature field near steady-state (**~80% scan progress**, e.g. laser center near `x ~ 1000-1100 um` on the `1400 um` track), and export a single compressed archive **`planB_temp_slices.npz`** with keys for each `<cid>` in `["P100_V2000", "P200_V2600", "P250_V2600", "P350_V2300"]`:
- `<cid>__T_xz`: 2D float32 array of centerline (`y = 0`) longitudinal slice `(Nx, Nz)` in Kelvin (oriented so `z=0` is bottom and `z=-1` is top surface, or include `z_top_is_last=1/0`).
- `<cid>__T_yz`: 2D float32 array of full-width mirrored transverse cross-section `(2*Ny-1, Nz)` at the x-location of maximum melt-pool depth.
- `<cid>__meta`: 1D float64 array `[dx_um, dy_um, dz_um, x_laser_um, T_max_K, T_surf_max_K, W_pred_um, D_pred_um]`.

Total runtime on RTX 3090: ~6-8 seconds.
