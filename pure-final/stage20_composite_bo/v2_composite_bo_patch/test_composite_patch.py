"""Verification suite for Option 1 Composite Forward-Physics GP Inversion."""
from __future__ import annotations

import math
import time
import numpy as np

from composite_forward_optimizer import (
    batch_profile_error_6slice,
    extract_forward_observables,
    optimize_case_composite,
)
from contour_metrics_final import shape_error
from pilot_optimizer_final import (
    DEFAULT_COUPLED_I_SCALE,
    DEFAULT_COUPLED_Q_SCALE,
    DEFAULT_Q_SURF_CAP,
    DEFAULT_VOL_LINE_CAP,
    surface_flux_vec,
    volume_line_intensity_vec,
)


def test_6slice_batch_profile_error_matches_exact_shape_error():
    target = {"W_um": 106.79, "D_um": 55.42, "p": 1.8135, "q": 0.7058}
    d_true = 56.5263
    depths = np.array([0.0, 2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5, 47.5, 52.5, d_true])
    widths = np.array([105.35, 105.35, 104.72, 103.39, 101.17, 98.15, 94.03, 88.91, 82.13, 73.07, 60.52, 40.89, 0.0])
    exact = shape_error(depths, widths, target, d_sim_um=d_true)
    w25 = np.interp(0.25 * d_true, depths, widths)
    w50 = np.interp(0.50 * d_true, depths, widths)
    w75 = np.interp(0.75 * d_true, depths, widths)
    w90 = np.interp(0.90 * d_true, depths, widths)
    approx = float(
        batch_profile_error_6slice(
            np.array([widths[0]]),
            np.array([d_true]),
            np.array([w25]),
            np.array([w50]),
            np.array([w75]),
            np.array([w90]),
            target["W_um"],
            target["D_um"],
            target["p"],
            target["q"],
        )[0]
    )
    exact_6 = shape_error(np.array([0.0, 0.25*d_true, 0.50*d_true, 0.75*d_true, 0.90*d_true, d_true]),
                          np.array([widths[0], w25, w50, w75, w90, 0.0]), target, d_sim_um=d_true)
    assert abs(approx - exact_6) < 0.10, f"Vectorized quad mismatch: {approx:.3f} vs {exact_6:.3f}"
    assert abs(approx - exact) < 1.80, f"6-slice vs full mismatch: approx={approx:.2f} vs exact={exact:.2f}"
    print(f"[PASS] 1. 6-slice batch profile error matches exact shape_error ({approx:.2f}% vs {exact:.2f}%)")


def test_composite_optimizer_fast_convergence_and_thermal_envelope():
    P, V = 400.0, 3500.0
    target = {"W_um": 106.79, "D_um": 55.42, "p": 1.8135, "q": 0.7058}
    # Realistic smooth forward melt pool mock centered near Stage 19 P400_V3500 solution
    def mock_forward_warp(params):
        arr = np.array([[params["eta"], params["chi"], params["H_um"], params["kappa_v"]]])
        q_s = float(surface_flux_vec(arr, P, 28.9025)[0])
        i_v = float(volume_line_intensity_vec(arr, P, V, 28.9025)[0])
        c_idx = q_s / DEFAULT_COUPLED_Q_SCALE + i_v / DEFAULT_COUPLED_I_SCALE
        assert q_s <= DEFAULT_Q_SURF_CAP + 1e-5
        assert i_v <= DEFAULT_VOL_LINE_CAP + 1e-5
        assert c_idx <= 1.0 + 1e-5

        eta, chi, H, kv = params["eta"], params["chi"], params["H_um"], params["kappa_v"]
        W = 106.79 * (eta / 0.55) ** 0.75 * (kv / 1.75) ** 0.28 * (H / 75.0) ** (-0.18)
        D = 55.42 * (eta / 0.55) ** 0.85 * (H / 75.0) ** 0.45 * (1.0 - 0.35 * (chi - 0.22))
        p_sim = 1.81 + 0.35 * (0.22 - chi)
        q_sim = 0.71 + 0.15 * (0.22 - chi)
        depths = np.linspace(0.0, D, 21)
        widths = W * np.power(np.maximum(0.0, 1.0 - np.power(depths / D, 1.0 / q_sim)), 1.0 / p_sim)
        ew = 100.0 * (W / target["W_um"] - 1.0)
        ed = 100.0 * (D / target["D_um"] - 1.0)
        ep = shape_error(depths, widths, target, d_sim_um=D)
        t_surf = 3800.0 + 35.0 * q_s + 2000.0 * i_v
        t_cell = t_surf - 60.0 + 800.0 * max(0.0, i_v - 0.18)
        return {
            "status": "complete",
            "W_pred_um": float(W),
            "D_pred_um": float(D),
            "objectives": [abs(ew), abs(ed), ep],
            "max_cell_T_K": float(t_cell),
            "max_surface_T_K": float(t_surf),
            "profile": {
                "W_surface_um": float(W),
                "D_um": float(D),
                "profile_depth_um": depths.tolist(),
                "profile_width_um": widths.tolist(),
            },
        }

    t0 = time.perf_counter()
    out5 = optimize_case_composite(
        mock_forward_warp, P, V, target, init_mode="simplex5", n_budget=14, seed=1701
    )
    dt5 = time.perf_counter() - t0
    assert out5["n_evaluations"] == 14 and out5["n_failed"] == 0
    assert out5["first_all_threshold_hit_attempt"] is not None
    assert out5["first_all_threshold_hit_attempt"] <= 10, f"Too slow: hit#{out5['first_all_threshold_hit_attempt']}"
    assert out5["best_joint_score"] < 0.50
    print(
        f"[PASS] 2. Composite GP (simplex5): hit#{out5['first_all_threshold_hit_attempt']}/14, "
        f"best S={out5['best_joint_score']:.3f} (CPU optimizer overhead={dt5:.2f}s for 9 BO steps)"
    )

    out8 = optimize_case_composite(
        mock_forward_warp, P, V, target, init_mode="parego8", n_budget=14, seed=1701
    )
    assert out8["n_evaluations"] == 14 and out8["n_failed"] == 0
    assert out8["first_all_threshold_hit_attempt"] is not None
    assert out8["best_joint_score"] < 0.50
    print(
        f"[PASS] 3. Composite GP (parego8):  hit#{out8['first_all_threshold_hit_attempt']}/14, "
        f"best S={out8['best_joint_score']:.3f}"
    )

    out_es = optimize_case_composite(
        mock_forward_warp, P, V, target, init_mode="simplex5", n_budget=16, early_stop_score=0.70, seed=1701
    )
    assert out_es["early_stopped"] is True and out_es["n_evaluations"] <= 10
    print(
        f"[PASS] 4. Early stopping verified: stopped at eval#{out_es['n_evaluations']} with S={out_es['best_joint_score']:.3f}"
    )


if __name__ == "__main__":
    test_6slice_batch_profile_error_matches_exact_shape_error()
    test_composite_optimizer_fast_convergence_and_thermal_envelope()
    print("ALL OPTION 1 COMPOSITE FORWARD-GP TESTS PASSED!")
