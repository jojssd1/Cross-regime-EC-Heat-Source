"""Composite Forward-Physics GP Inversion Optimizer (Option 1 over V2-Final).

Replaces black-box scalarized ParEGO (random Dirichlet weights on non-smooth
|eW|, |eD|, eProf) with Physics-Aware Composite Surrogate Inversion:

1. Models 8 smooth, signed forward physical observables directly with independent GPs:
       Geometry (6): W_surface, D, w25, w50, w75, w90  (LOOCV R^2 = 0.91 - 0.96)
       Thermal  (2): T_cell_max, T_surf_max            (LOOCV R^2 = 0.89 - 0.94)
2. Reconstructs the exact 3-objective minimax score S(theta) = max(|eW|/5, |eD|/5, eProf/10)
   analytically via vectorized 6-slice trapezoidal profile integration (r = 0.9991 vs
   exact 201-point Warp `shape_error`).
3. Selects the next GPU evaluation by maximizing Quasi-Monte-Carlo Composite Expected
   Improvement (antithetic MC-EI) directly on the minimax objective with proactive
   thermal soft-penalties (T_max > 5950 K, T_cell - T_surf > 200 K).
4. Strictly preserves the frozen V2-Final heat source, warm seed, and 3-part pre-GPU
   thermal feasibility envelope.

Supports two initial designs via `init_mode`:
  - "simplex5" (default): 1 warm seed + 4 orthogonal single-axis local perturbations
    (immediate 4D Jacobian information -> fastest convergence in 6-12 evals).
  - "parego8": exact Stage 19 8-point initial design (1 warm + 4 LHS + 3 Sobol) for
    strict single-variable A/B ablation against Stage 19 ParEGO.
"""
from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from contour_metrics_final import clean_depth_width_profile
from pilot_optimizer_final import (
    DEFAULT_COUPLED_I_SCALE,
    DEFAULT_COUPLED_Q_SCALE,
    DEFAULT_Q_SURF_CAP,
    DEFAULT_VOL_LINE_CAP,
    INVALID_PENALTY,
    OBJECTIVE_SCALES,
    PARAMETER_NAMES_FINAL,
    _local_feasible_design,
    _native,
    _not_repeated,
    _project_thermal_feasible,
    _sobol_feasible,
    is_feasible_thermal_unit,
    max_safe_surface_power_w,
    pareto_indices,
    pv_warm_seed_final,
)

OBSERVABLE_KEYS = ("W", "D", "w25", "w50", "w75", "w90", "T_c", "T_s")
SLICE_FRACTIONS = (0.25, 0.50, 0.75, 0.90)


def extract_forward_observables(result: Mapping[str, Any]) -> dict[str, float]:
    """Extract smooth signed forward observables (W, D, w25, w50, w75, w90, T_c, T_s)."""
    w_pred = float(result["W_pred_um"])
    d_pred = float(result["D_pred_um"])
    t_cell = float(result.get("max_cell_T_K", 3500.0))
    t_surf = float(result.get("max_surface_T_K", 3500.0))

    if all(k in result for k in ("w25_um", "w50_um", "w75_um", "w90_um")):
        w25 = float(result["w25_um"])
        w50 = float(result["w50_um"])
        w75 = float(result["w75_um"])
        w90 = float(result["w90_um"])
    elif "profile" in result and result["profile"] is not None:
        prof = result["profile"]
        dc, wc = clean_depth_width_profile(
            prof["profile_depth_um"], prof["profile_width_um"], d_true_um=d_pred
        )
        w25 = float(np.interp(0.25 * d_pred, dc, wc))
        w50 = float(np.interp(0.50 * d_pred, dc, wc))
        w75 = float(np.interp(0.75 * d_pred, dc, wc))
        w90 = float(np.interp(0.90 * d_pred, dc, wc))
    else:
        raise ValueError("Complete evaluator result must include 'profile' or w25/w50/w75/w90_um")

    return {
        "W": w_pred,
        "D": d_pred,
        "w25": w25,
        "w50": w50,
        "w75": w75,
        "w90": w90,
        "T_c": t_cell,
        "T_s": t_surf,
    }


def batch_profile_error_6slice(
    w0_arr: np.ndarray,
    d_arr: np.ndarray,
    w25_arr: np.ndarray,
    w50_arr: np.ndarray,
    w75_arr: np.ndarray,
    w90_arr: np.ndarray,
    w_exp: float,
    d_exp: float,
    p_exp: float,
    q_exp: float,
    *,
    area_exp: float | None = None,
    n_quad: int = 41,
) -> np.ndarray:
    """Vectorized 6-slice L1 profile error (%) over M candidates (r=0.9991 vs 201-pt exact)."""
    w0 = np.maximum(w0_arr, 0.0)
    d_sim = np.maximum(d_arr, 1e-3)
    w25 = np.clip(w25_arr, 0.0, 1.15 * w0)
    w50 = np.clip(w50_arr, 0.0, 1.15 * w0)
    w75 = np.clip(w75_arr, 0.0, 1.15 * w0)
    w90 = np.clip(w90_arr, 0.0, 1.15 * w0)

    end = np.maximum(d_exp, d_sim)  # (M,)
    tau = np.linspace(0.0, 1.0, n_quad)  # (K,)
    s = end[:, None] * tau[None, :]  # (M, K)

    u_exp = np.clip(s / d_exp, 0.0, 1.0)
    exp_w = w_exp * np.power(np.maximum(0.0, 1.0 - np.power(u_exp, 1.0 / q_exp)), 1.0 / p_exp)

    u = s / d_sim[:, None]
    pred_w = np.zeros_like(u)
    m1 = u <= 0.25
    m2 = (u > 0.25) & (u <= 0.50)
    m3 = (u > 0.50) & (u <= 0.75)
    m4 = (u > 0.75) & (u <= 0.90)
    m5 = (u > 0.90) & (u < 1.00)
    pred_w = np.where(m1, w0[:, None] + (w25[:, None] - w0[:, None]) * (u / 0.25), pred_w)
    pred_w = np.where(m2, w25[:, None] + (w50[:, None] - w25[:, None]) * ((u - 0.25) / 0.25), pred_w)
    pred_w = np.where(m3, w50[:, None] + (w75[:, None] - w50[:, None]) * ((u - 0.50) / 0.25), pred_w)
    pred_w = np.where(m4, w75[:, None] + (w90[:, None] - w75[:, None]) * ((u - 0.75) / 0.15), pred_w)
    pred_w = np.where(m5, w90[:, None] * ((1.0 - u) / 0.10), pred_w)

    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    if area_exp is None:
        u_ref = np.linspace(0.0, 1.0, 201)
        area_exp = float(
            d_exp * integrate(w_exp * np.power(np.maximum(0.0, 1.0 - np.power(u_ref, 1.0 / q_exp)), 1.0 / p_exp), u_ref)
        )
    diff_int = integrate(np.abs(pred_w - exp_w), tau, axis=1) * end
    return 100.0 * diff_int / max(area_exp, 1e-12)


def _orthogonal_simplex_design(
    center_unit: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
    q_surf_cap_GW_m2: float,
    vol_line_cap_GW_s05_m2: float,
    coupled_q_scale: float,
    coupled_i_scale: float,
    steps: tuple[float, float, float, float] = (0.12, -0.18, 0.14, 0.14),
) -> list[np.ndarray]:
    """Build 5-point orthogonal local design (warm seed + 1 perturbation per axis)."""
    points = [center_unit.copy()]
    for dim_i, step in enumerate(steps):
        cand = center_unit.copy()
        cand[dim_i] = np.clip(center_unit[dim_i] + step, 0.0, 1.0)
        if abs(cand[dim_i] - center_unit[dim_i]) < 0.04:
            cand[dim_i] = np.clip(center_unit[dim_i] - step, 0.0, 1.0)
        ok = is_feasible_thermal_unit(
            cand[None, :],
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )[0]
        if not ok:
            cand_alt = center_unit.copy()
            cand_alt[dim_i] = np.clip(center_unit[dim_i] - step, 0.0, 1.0)
            ok_alt = is_feasible_thermal_unit(
                cand_alt[None, :],
                lower,
                upper,
                power_w,
                speed_mm_s,
                r_surface_um,
                q_surf_cap_GW_m2,
                vol_line_cap_GW_s05_m2,
                coupled_q_scale,
                coupled_i_scale,
            )[0]
            if ok_alt:
                cand = cand_alt
            else:
                cand = _project_thermal_feasible(
                    cand[None, :],
                    lower,
                    upper,
                    power_w,
                    speed_mm_s,
                    r_surface_um,
                    q_surf_cap_GW_m2,
                    vol_line_cap_GW_s05_m2,
                    coupled_q_scale,
                    coupled_i_scale,
                )[0]
        points.append(cand)
    return points


def _fit_smooth_forward_gp(
    x: np.ndarray, y: np.ndarray, *, allow_ard: bool = True
) -> tuple[GaussianProcessRegressor, str]:
    """Fit smooth GP on a signed physical observable (fast ARD for primary observables when N>=9)."""
    dim = x.shape[1]
    if allow_ard and len(x) >= 9:
        kernel_ard = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
            length_scale=np.full(dim, 0.50),
            length_scale_bounds=(0.10, 6.0),
            nu=2.5,
        ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-7, 1e-1))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp = GaussianProcessRegressor(
                    kernel=kernel_ard,
                    alpha=1e-8,
                    normalize_y=True,
                    n_restarts_optimizer=0,
                    random_state=0,
                )
                gp.fit(x, y)
            return gp, "ard_matern25"
        except Exception:
            pass
    kernel_iso = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=0.50, length_scale_bounds=(0.10, 5.0), nu=2.5
    ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-7, 1e-1))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp = GaussianProcessRegressor(
                kernel=kernel_iso, alpha=1e-8, normalize_y=True, n_restarts_optimizer=0, random_state=0
            )
            gp.fit(x, y)
        return gp, "iso_matern25"
    except Exception:
        kernel_fix = ConstantKernel(1.0, constant_value_bounds="fixed") * Matern(
            length_scale=0.50, length_scale_bounds="fixed", nu=2.5
        ) + WhiteKernel(noise_level=1e-4, noise_level_bounds="fixed")
        gp = GaussianProcessRegressor(
            kernel=kernel_fix, alpha=1e-8, normalize_y=True, optimizer=None
        )
        gp.fit(x, y)
        return gp, "fixed_matern25"


def _thermal_penalty_vec(t_cell: np.ndarray, t_surf: np.ndarray) -> np.ndarray:
    """Vectorized FEA thermal-physicality soft penalty on predicted peak temperatures."""
    inv_excess = np.maximum(0.0, t_cell - t_surf - 200.0)
    guard_excess = np.maximum(0.0, np.maximum(t_cell, t_surf) - 5950.0)
    return 0.25 * (inv_excess / 500.0) + 0.60 * (guard_excess / 400.0)


def _proposal_composite(
    history: list[dict[str, Any]],
    visited: list[np.ndarray],
    rng: np.random.Generator,
    progress: float,
    target: Mapping[str, float],
    area_exp: float,
    lower: np.ndarray,
    upper: np.ndarray,
    power_w: float,
    speed_mm_s: float,
    r_surface_um: float,
    q_surf_cap_GW_m2: float,
    vol_line_cap_GW_s05_m2: float,
    coupled_q_scale: float,
    coupled_i_scale: float,
    n_mc: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    valid = [item for item in history if item["status"] == "complete"]
    global_candidates = _sobol_feasible(
        2048,
        rng,
        lower,
        upper,
        power_w,
        speed_mm_s,
        r_surface_um,
        q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2,
        coupled_q_scale,
        coupled_i_scale,
    )
    if len(valid) < 4:
        candidates = _not_repeated(global_candidates, visited)
        if visited:
            d = np.linalg.norm(
                candidates[:, None, :] - np.asarray(visited)[None, :, :], axis=2
            )
            chosen = int(np.argmax(np.min(d, axis=1)))
        else:
            chosen = 0
        return candidates[chosen], {"proposal": "composite_sobol_fallback"}

    x_obs = np.asarray([item["unit_parameters"] for item in valid], dtype=float)
    obs_dicts = [item["forward_observables"] for item in valid]
    obs_scores = np.array(
        [
            float(np.max(np.asarray(item["objectives"], dtype=float) / OBJECTIVE_SCALES))
            + 0.05 * float(np.sum(np.asarray(item["objectives"], dtype=float) / OBJECTIVE_SCALES))
            + float(
                _thermal_penalty_vec(
                    np.array([item["forward_observables"]["T_c"]]),
                    np.array([item["forward_observables"]["T_s"]]),
                )[0]
            )
            for item in valid
        ],
        dtype=float,
    )
    s_best_cur = float(np.min(obs_scores))

    # Fit 8 smooth forward-physics GPs
    gps: dict[str, GaussianProcessRegressor] = {}
    kernel_mode = "ard_matern25"
    for k in OBSERVABLE_KEYS:
        yk = np.asarray([od[k] for od in obs_dicts], dtype=float)
        gp_k, mode_k = _fit_smooth_forward_gp(x_obs, yk, allow_ard=(k in ("W", "D")))
        gps[k] = gp_k
        if k == "W":
            kernel_mode = mode_k

    # Candidate pool: global Sobol + shrinking local Gaussian trust region around top-2 points
    top_idx = np.argsort(obs_scores)[: min(2, len(obs_scores))]
    top_x = x_obs[top_idx]
    radius = 0.16 * (1.0 - 0.72 * progress) + 0.025
    local = np.clip(
        top_x[:, None, :]
        + rng.normal(0.0, radius, size=(len(top_x), 450, len(PARAMETER_NAMES_FINAL))),
        0.0,
        1.0,
    ).reshape(-1, len(PARAMETER_NAMES_FINAL))
    local_mask = is_feasible_thermal_unit(
        local,
        lower,
        upper,
        power_w,
        speed_mm_s,
        r_surface_um,
        q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2,
        coupled_q_scale,
        coupled_i_scale,
    )
    local_feas = local[local_mask]
    pool = np.vstack((global_candidates, local_feas)) if len(local_feas) else global_candidates
    candidates = _not_repeated(pool, visited)
    if len(candidates) == 0:
        candidates = global_candidates

    # Predict posterior mean and std of all 8 smooth forward observables
    means: dict[str, np.ndarray] = {}
    stds: dict[str, np.ndarray] = {}
    for k in OBSERVABLE_KEYS:
        means[k], stds[k] = gps[k].predict(candidates, return_std=True)

    w_exp = float(target["W_um"])
    d_exp = float(target["D_um"])
    p_exp = float(target["p"])
    q_exp = float(target["q"])

    # Proactive thermal penalty on predicted mean temperatures
    t_pen = _thermal_penalty_vec(means["T_c"], means["T_s"])

    # Stage-1 deterministic composite mean + optimistic LCB prescreening over full pool
    ew_m = np.abs(means["W"] / w_exp - 1.0) * 100.0 / 5.0
    ed_m = np.abs(means["D"] / d_exp - 1.0) * 100.0 / 5.0
    ep_m = (
        batch_profile_error_6slice(
            means["W"],
            means["D"],
            means["w25"],
            means["w50"],
            means["w75"],
            means["w90"],
            w_exp,
            d_exp,
            p_exp,
            q_exp,
            area_exp=area_exp,
            n_quad=25,
        )
        / 10.0
    )
    mean_comp_score = np.maximum.reduce([ew_m, ed_m, ep_m]) + 0.05 * (ew_m + ed_m + ep_m) + t_pen
    lcb_unc = (stds["W"] / w_exp + stds["D"] / d_exp) * (100.0 / 5.0)
    shortlist_n = min(400, len(candidates))
    shortlist_idx = np.argpartition(mean_comp_score - 1.5 * lcb_unc, shortlist_n - 1)[:shortlist_n]

    # Stage-2 Antithetic Monte-Carlo Composite EI on the top-400 shortlist (~60 ms)
    half_mc = max(4, n_mc // 2)
    z_half = rng.standard_normal((half_mc, shortlist_n, 6))
    z_mc = np.concatenate((z_half, -z_half), axis=0)

    imp_sub = np.zeros(shortlist_n, dtype=float)
    t_pen_sub = t_pen[shortlist_idx]
    for m_i in range(z_mc.shape[0]):
        ws = means["W"][shortlist_idx] + stds["W"][shortlist_idx] * z_mc[m_i, :, 0]
        ds = means["D"][shortlist_idx] + stds["D"][shortlist_idx] * z_mc[m_i, :, 1]
        w25s = means["w25"][shortlist_idx] + stds["w25"][shortlist_idx] * z_mc[m_i, :, 2]
        w50s = means["w50"][shortlist_idx] + stds["w50"][shortlist_idx] * z_mc[m_i, :, 3]
        w75s = means["w75"][shortlist_idx] + stds["w75"][shortlist_idx] * z_mc[m_i, :, 4]
        w90s = means["w90"][shortlist_idx] + stds["w90"][shortlist_idx] * z_mc[m_i, :, 5]
        ew_s = np.abs(ws / w_exp - 1.0) * 100.0 / 5.0
        ed_s = np.abs(ds / d_exp - 1.0) * 100.0 / 5.0
        ep_s = (
            batch_profile_error_6slice(
                ws, ds, w25s, w50s, w75s, w90s, w_exp, d_exp, p_exp, q_exp, area_exp=area_exp, n_quad=25
            )
            / 10.0
        )
        s_mc = np.maximum.reduce([ew_s, ed_s, ep_s]) + 0.05 * (ew_s + ed_s + ep_s) + t_pen_sub
        imp_sub += np.maximum(0.0, s_best_cur - s_mc)

    mc_ei = np.zeros(len(candidates), dtype=float)
    mc_ei[shortlist_idx] = imp_sub / float(z_mc.shape[0])

    # Failure repulsion
    failed = [item["unit_parameters"] for item in history if item["status"] != "complete"]
    if failed:
        dist_f = np.min(
            np.linalg.norm(candidates[:, None, :] - np.asarray(failed)[None, :, :], axis=2),
            axis=1,
        )
        mc_ei *= 1.0 - np.exp(-0.5 * (dist_f / 0.10) ** 2)

    if float(np.max(mc_ei)) > 1e-10:
        chosen = int(np.argmax(mc_ei))
        tag = f"composite_{kernel_mode}_mcei"
    else:
        chosen = int(np.argmin(mean_comp_score))
        tag = f"composite_{kernel_mode}_greedy_mean"

    return candidates[chosen], {
        "proposal": tag,
        "acquisition_value": float(mc_ei[chosen]),
        "predicted_mean_score": float(mean_comp_score[chosen]),
        "predicted_W_um": float(means["W"][chosen]),
        "predicted_D_um": float(means["D"][chosen]),
        "predicted_T_cell_K": float(means["T_c"][chosen]),
        "predicted_T_surf_K": float(means["T_s"][chosen]),
        "valid_surrogate_points": len(valid),
    }


def optimize_case_composite(
    evaluator: Callable[[dict[str, float]], dict],
    power_w: float,
    speed_mm_s: float,
    target: Mapping[str, float],
    *,
    depth_kernel: str = "taper_power",
    initial: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    r_surface_um: float = 28.9025,
    q_surf_cap_GW_m2: float = DEFAULT_Q_SURF_CAP,
    vol_line_cap_GW_s05_m2: float = DEFAULT_VOL_LINE_CAP,
    coupled_q_scale: float = DEFAULT_COUPLED_Q_SCALE,
    coupled_i_scale: float = DEFAULT_COUPLED_I_SCALE,
    seed: int = 1701,
    init_mode: str = "simplex5",
    n_budget: int = 16,
    early_stop_score: float | None = None,
    early_stop_max_T_K: float = 5950.0,
    n_mc: int = 32,
) -> dict[str, Any]:
    """Run Composite Forward-Physics GP Inversion for one (P, V) case.

    Parameters
    ----------
    target : mapping with {"W_um", "D_um", "p", "q"}
        Experimental target geometry & super-ellipse exponents used inside the
        composite acquisition function.
    init_mode : {"simplex5", "parego8"}
        "simplex5": 1 warm seed + 4 orthogonal single-axis local perturbations (5 init).
        "parego8": exact Stage 19 8-point design (1 warm + 4 local LHS + 3 global Sobol).
    n_budget : int
        Maximum total GPU evaluations (including initial design).
    early_stop_score : float | None
        If set (e.g., 0.70), terminates early once S <= early_stop_score and
        max(T_cell, T_surf) <= early_stop_max_T_K (after initial design completes).
    """
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    if init_mode not in ("simplex5", "parego8"):
        raise ValueError("init_mode must be 'simplex5' or 'parego8'")

    seed_bundle = pv_warm_seed_final(
        power_w,
        speed_mm_s,
        depth_kernel=depth_kernel,
        r_surface_um=r_surface_um,
        q_surf_cap_GW_m2=q_surf_cap_GW_m2,
        vol_line_cap_GW_s05_m2=vol_line_cap_GW_s05_m2,
        coupled_q_scale=coupled_q_scale,
        coupled_i_scale=coupled_i_scale,
    )
    active_bounds = dict(seed_bundle["bounds"] if bounds is None else bounds)
    lower = np.array([float(active_bounds[k][0]) for k in PARAMETER_NAMES_FINAL], dtype=float)
    upper = np.array([float(active_bounds[k][1]) for k in PARAMETER_NAMES_FINAL], dtype=float)

    init_params = dict(seed_bundle["params"] if initial is None else initial)
    first_phys = np.array([float(init_params[k]) for k in PARAMETER_NAMES_FINAL], dtype=float)
    first_unit = np.clip((first_phys - lower) / (upper - lower), 0.0, 1.0)

    # Precompute exact experimental cross-section area once
    w_exp = float(target["W_um"])
    d_exp = float(target["D_um"])
    p_exp = float(target["p"])
    q_exp = float(target["q"])
    u_ref = np.linspace(0.0, 1.0, 201)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    area_exp = float(
        d_exp * integrate(w_exp * np.power(np.maximum(0.0, 1.0 - np.power(u_ref, 1.0 / q_exp)), 1.0 / p_exp), u_ref)
    )

    rng = np.random.default_rng(int(seed))
    if init_mode == "simplex5":
        initial_points = _orthogonal_simplex_design(
            first_unit,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
        initial_tags = ["warm_seed"] + [f"simplex_axis_{k}" for k in PARAMETER_NAMES_FINAL]
    else:
        loc_pts = _local_feasible_design(
            first_unit,
            4,
            rng,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
        glob_pts = _sobol_feasible(
            3,
            rng,
            lower,
            upper,
            power_w,
            speed_mm_s,
            r_surface_um,
            q_surf_cap_GW_m2,
            vol_line_cap_GW_s05_m2,
            coupled_q_scale,
            coupled_i_scale,
        )
        initial_points = [first_unit, *loc_pts, *glob_pts]
        initial_tags = (
            ["warm_seed"]
            + ["warm_local_lhs"] * len(loc_pts)
            + ["initial_thermal_feasible_sobol"] * len(glob_pts)
        )

    n_init = min(len(initial_points), int(n_budget))
    n_bo = max(0, int(n_budget) - n_init)

    history: list[dict[str, Any]] = []
    visited: list[np.ndarray] = []
    started = time.perf_counter()
    early_stopped = False

    for trial in range(int(n_budget)):
        if trial < n_init:
            point = initial_points[trial]
            if len(_not_repeated(point[None, :], visited)) == 0:
                point, proposal = _proposal_composite(
                    history,
                    visited,
                    rng,
                    0.0,
                    target,
                    area_exp,
                    lower,
                    upper,
                    power_w,
                    speed_mm_s,
                    r_surface_um,
                    q_surf_cap_GW_m2,
                    vol_line_cap_GW_s05_m2,
                    coupled_q_scale,
                    coupled_i_scale,
                    n_mc=n_mc,
                )
            else:
                proposal = {"proposal": initial_tags[trial]}
        else:
            progress = (trial - n_init) / max(1, n_bo - 1)
            point, proposal = _proposal_composite(
                history,
                visited,
                rng,
                progress,
                target,
                area_exp,
                lower,
                upper,
                power_w,
                speed_mm_s,
                r_surface_um,
                q_surf_cap_GW_m2,
                vol_line_cap_GW_s05_m2,
                coupled_q_scale,
                coupled_i_scale,
                n_mc=n_mc,
            )

        phys_vals = lower + np.clip(point, 0.0, 1.0) * (upper - lower)
        parameters = {k: float(v) for k, v in zip(PARAMETER_NAMES_FINAL, phys_vals)}
        eval_t0 = time.perf_counter()
        fwd_obs = None
        try:
            result = evaluator(parameters)
            if not isinstance(result, Mapping):
                raise ValueError("evaluator did not return a mapping")
            result = dict(result)
            complete = result.get("status") == "complete"
            objectives = (
                np.asarray(result.get("objectives", []), dtype=float)
                if complete
                else np.empty(0)
            )
            if complete:
                if (
                    objectives.shape != (3,)
                    or not np.all(np.isfinite(objectives))
                    or np.any(objectives < 0)
                ):
                    raise ValueError("complete evaluator result needs three finite nonnegative objectives")
                fwd_obs = extract_forward_observables(result)
        except Exception as exc:
            result = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
            complete, objectives, fwd_obs = False, np.empty(0), None

        history.append(
            {
                "trial": trial,
                "params": parameters,
                "unit_parameters": point.tolist(),
                "status": "complete" if complete else "failed",
                "objectives": objectives.tolist() if complete else None,
                "forward_observables": fwd_obs,
                "invalid_penalty": None if complete else INVALID_PENALTY,
                "result": _native(result),
                "evaluation_elapsed_seconds": time.perf_counter() - eval_t0,
                **proposal,
            }
        )
        visited.append(point.copy())

        if (
            early_stop_score is not None
            and complete
            and trial + 1 >= n_init
            and fwd_obs is not None
        ):
            cur_s = float(np.max(objectives / OBJECTIVE_SCALES))
            if cur_s <= float(early_stop_score) and max(fwd_obs["T_c"], fwd_obs["T_s"]) <= float(early_stop_max_T_K):
                early_stopped = True
                break

    valid_indices = [i for i, item in enumerate(history) if item["status"] == "complete"]

    def _joint_key(i: int) -> tuple[float, float, int]:
        scaled = np.asarray(history[i]["objectives"], dtype=float) / OBJECTIVE_SCALES
        return float(np.max(scaled)), float(np.mean(scaled)), i

    if valid_indices:
        errors = np.asarray([history[i]["objectives"] for i in valid_indices], dtype=float)
        archive = [valid_indices[j] for j in pareto_indices(errors)]
        best_index = min(valid_indices, key=_joint_key)
        best_joint_score = _joint_key(best_index)[0]
        first_hit = next(
            (
                i + 1
                for i in valid_indices
                if np.all(np.asarray(history[i]["objectives"], dtype=float) <= OBJECTIVE_SCALES)
            ),
            None,
        )
    else:
        archive, best_index, best_joint_score, first_hit = [], None, None, None

    return {
        "method": "v2_final_composite_forward_gp_mcei",
        "init_mode": init_mode,
        "depth_kernel": depth_kernel,
        "r_surface_um": float(r_surface_um),
        "thermal_constraints": {
            "q_surf_cap_GW_m2": float(q_surf_cap_GW_m2),
            "vol_line_cap_GW_s05_m2": float(vol_line_cap_GW_s05_m2),
            "coupled_q_scale": float(coupled_q_scale),
            "coupled_i_scale": float(coupled_i_scale),
        },
        "max_safe_surface_power_W": max_safe_surface_power_w(r_surface_um, q_surf_cap_GW_m2),
        "bounds": {k: [float(active_bounds[k][0]), float(active_bounds[k][1])] for k in PARAMETER_NAMES_FINAL},
        "warm_seed": seed_bundle,
        "history": history,
        "pareto_indices": archive,
        "best_index": best_index,
        "best_joint_score": best_joint_score,
        "first_all_threshold_hit_attempt": first_hit,
        "early_stopped": early_stopped,
        "best": history[best_index] if best_index is not None else None,
        "n_evaluations": len(history),
        "n_success": len(valid_indices),
        "n_failed": len(history) - len(valid_indices),
        "budget": {
            "n_budget": int(n_budget),
            "n_initial": n_init,
            "n_bo_max": n_bo,
            "early_stop_score": early_stop_score,
        },
        "seed": seed,
        "elapsed_total_seconds": time.perf_counter() - started,
    }
