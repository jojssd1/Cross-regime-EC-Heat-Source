"""Lightweight Physics & Numerical Verification Suite for Appendix B and Fig. 7.

Strictly uses ONLY Train-47 representative cases (zero Holdout-14 contact).
Runs in ~35 seconds total on RTX 3090 and produces three publication audits:

  Audit A (Appendix B): Domain-depth independence (Lz = 400 vs. 800 um) AND full
      RK2 energy-conservation ledger (`energy_diagnostics=True`) on 3 representative
      cases spanning conduction -> mid-transition -> deep-transition:
          P150_V2900 (conduction), P200_V1700 (mid-transition), P500_V2600 (deep-transition).

  Audit B (Fig. 7): Finite-depth `taper_power:1.5` vs. matched-mean-depth exponential
      tail (`trunc_exp`, p=5.0, H_exp = 5*ell where ell = H / 3.5) at Lz = 800 um:
      quantifies analytical volumetric heat leakage below the fusion boundary (d > D)
      and below the finite cutoff (d > H), plus extracts full centerline vertical
      peak temperature profiles T(y=0, d) and solid-HAZ thermal gradients |dT/dz|.

  Audit C (Thermal Profile Closure): Replays Stage 21's two flagged cases
      (`P300_V1700`, `P300_V2300`) under BOTH Stage 21 raw optima and Stage 22 M2
      evaporation-ridge-aligned optima, extracting exact co-located centerline
      vertical peak temperature profiles T(y=0, d) from top face d=0 um downward.

Usage (from project root):
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run --no-capture-output -n pytorch-gpu python -B stage23_final_closure_patch/run_appendix_physics_audit.py
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PATCH_DIR = Path(__file__).resolve().parent
if str(PATCH_DIR) not in sys.path:
    sys.path.insert(0, str(PATCH_DIR))

from contour_metrics_final import (
    area_fill_factor,
    shape_error,
    transverse_section_metrics,
)
from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal
from pilot_optimizer_final import _native


REP_CASES = ("P150_V2900", "P200_V1700", "P500_V2600")
FLAGGED_CASES = ("P300_V1700", "P300_V2300")


def find_project_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).resolve()
    for cand in [Path.cwd(), PATCH_DIR.parent, PATCH_DIR]:
        if (cand / "Solver_runner/Solver/warp_solver.py").exists():
            return cand.resolve()
    raise FileNotFoundError(
        "Cannot locate Solver_runner/Solver/warp_solver.py; pass --project-root explicitly."
    )


def _read_csv_map(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["case_id"].strip(): r for r in csv.DictReader(f)}


def analytical_volumetric_tail_fraction(
    d_cut_um: float,
    h_um: float,
    depth_kernel: str,
    kernel_param: float,
) -> float:
    """Exact fraction of volumetric channel power deposited at depth d > d_cut_um."""
    if d_cut_um <= 0.0:
        return 1.0
    if d_cut_um >= h_um:
        return 0.0
    u = float(d_cut_um) / float(h_um)
    p = float(kernel_param)
    if depth_kernel == "taper_power":
        return float((1.0 - u) ** (p + 1.0))
    if depth_kernel == "trunc_exp":
        denom = -math.expm1(-p)
        cdf = (-math.expm1(-p * u)) / denom
        return float(max(0.0, 1.0 - cdf))
    cdf = ((p + 1.0) / p) * u - (1.0 / p) * (u ** (p + 1.0))
    return float(max(0.0, 1.0 - cdf))


class PhysicsAuditRunner:
    def __init__(self, project_root: Path, *, r_surface_um: float = 28.9025) -> None:
        solver_dir = project_root / "Solver_runner/Solver"
        if str(solver_dir) not in sys.path:
            sys.path.insert(0, str(solver_dir))
        from production_materials import load_production_materials
        from warp_solver import WarpThermalSolver
        import warp as wp

        self.Solver = WarpThermalSolver
        self.wp = wp
        self.material, self.evaporation, self.production_profile = load_production_materials()
        eval_cfg_path = project_root / "pure-final/stage4_warp_interface/evaluation_configuration.json"
        self.numerics = json.loads(eval_cfg_path.read_text(encoding="utf-8"))
        self.r_surface_um = float(r_surface_um)

    def run_single(
        self,
        target_row: dict[str, Any],
        params: dict[str, float],
        *,
        lz_um: float = 400.0,
        depth_kernel: str = "taper_power",
        kernel_param: float = 1.5,
        energy_diagnostics: bool = True,
    ) -> dict[str, Any]:
        source, solver = None, None
        domain_um = [
            float(self.numerics["domain_um"][0]),
            float(self.numerics["domain_um"][1]),
            float(lz_um),
        ]
        try:
            config = {
                "predicted_at_this_case": {
                    "eta": float(params["eta"]),
                    "chi": float(params["chi"]),
                    "H_um": float(params["H_um"]),
                    "kappa_v": float(params["kappa_v"]),
                },
                "fixed_params": {
                    "surface_radius_um": self.r_surface_um,
                    "a_x_um": self.r_surface_um,
                    "depth_kernel": depth_kernel,
                    "kernel_param": float(kernel_param),
                },
            }
            grid_um = float(self.numerics["grid_um"])
            spacing = grid_um * 1e-6
            shape = [int(round(dim / grid_um)) for dim in domain_um]
            source = FiniteDepthDualChannelSourceFinal(
                float(target_row["P_W"]), config, spacing, spacing, spacing, *shape
            )
            solver = self.Solver(
                material=self.material,
                source=source,
                nx=shape[0],
                ny=shape[1],
                nz=shape[2],
                dx=spacing,
                dy=spacing,
                dz=spacing,
                start_x_um=self.numerics["start_x_um"],
                section_distances_um=tuple(self.numerics["section_distances_um"]),
                device="cuda:0",
                evaporation=self.evaporation,
            )
            t0 = time.perf_counter()
            result = solver.run_simulation(
                speed_mm_s=float(target_row["V_mm_s"]),
                scan_length_um=self.numerics["scan_length_um"],
                dt_us=self.numerics["dt_us"],
                substeps=self.numerics["substeps"],
                energy_diagnostics=bool(energy_diagnostics),
                temperature_diagnostics=True,
            )
            solver_call_s = time.perf_counter() - t0

            sections = []
            for j, distance in enumerate(solver.section_distances):
                env = transverse_section_metrics(
                    solver.ny,
                    solver.nz,
                    solver.dy,
                    solver.dz,
                    source.ly,
                    source.lz,
                    result["section_peaks"][j],
                    self.material.T_solidus,
                    surface_temperature=result["section_face_peaks"][j],
                    y_symmetry=True,
                )
                sections.append((j, distance, env))
            best_j, best_sec, best = max(sections, key=lambda x: x[2]["D_um"])
            w, d = float(best["W_surface_um"]), float(best["D_um"])
            ew = 100.0 * (w / float(target_row["W_um"]) - 1.0)
            ed = 100.0 * (d / float(target_row["D_um"]) - 1.0)
            ep = shape_error(best["profile_depth_um"], best["profile_width_um"], target_row, d_sim_um=d)

            # Extract co-located centerline vertical peak temperature profile T_peak(y=0, depth_um)
            plane = np.asarray(result["section_peaks"][best_j], dtype=float)
            face = np.asarray(result["section_face_peaks"][best_j], dtype=float)
            nz = solver.nz
            dz_um = solver.dz * 1e6
            depths_um = [0.0] + [(k + 0.5) * dz_um for k in range(nz)]
            t_centerline_K = [float(face[0])] + [float(plane[0, nz - 1 - k]) for k in range(nz)]

            t_face0 = t_centerline_K[0]
            t_sub_max = max(t_centerline_K[1:])
            t_sub_max_depth_um = depths_um[1 + int(np.argmax(t_centerline_K[1:]))]
            colocated_inv_K = t_sub_max - t_face0

            # Compute solid-HAZ average vertical temperature gradient |dT/dz| over [D, D+100 um]
            d_arr = np.asarray(depths_um, dtype=float)
            t_arr = np.asarray(t_centerline_K, dtype=float)
            t_at_D = float(np.interp(d, d_arr, t_arr))
            t_at_D50 = float(np.interp(min(lz_um - 5.0, d + 50.0), d_arr, t_arr))
            t_at_D100 = float(np.interp(min(lz_um - 5.0, d + 100.0), d_arr, t_arr))
            haz_grad_50_K_per_um = (t_at_D - t_at_D50) / 50.0
            haz_grad_100_K_per_um = (t_at_D - t_at_D100) / 100.0

            # Analytical volumetric heat leakage below melt pool bottom D and below H
            vol_leak_below_D = analytical_volumetric_tail_fraction(d, float(params["H_um"]), depth_kernel, kernel_param)
            tot_leak_below_D = (1.0 - float(params["chi"])) * vol_leak_below_D

            out = {
                "case_id": target_row["case_id"],
                "P_W": float(target_row["P_W"]),
                "V_mm_s": float(target_row["V_mm_s"]),
                "lz_um": float(lz_um),
                "depth_kernel": depth_kernel,
                "kernel_param": float(kernel_param),
                "params": config["predicted_at_this_case"],
                "W_pred_um": w,
                "D_pred_um": d,
                "errW_pct": ew,
                "errD_pct": ed,
                "errProf_pct": ep,
                "fill_sim": area_fill_factor(best),
                "T_cell_K": float(result["max_cell_T_K"]),
                "T_surf_K": float(result["max_surface_T_K"]),
                "global_inversion_K": float(result["max_cell_T_K"] - result["max_surface_T_K"]),
                "section_centerline_face_T_K": float(t_face0),
                "section_centerline_sub_max_T_K": float(t_sub_max),
                "section_centerline_sub_max_depth_um": float(t_sub_max_depth_um),
                "section_colocated_inversion_K": float(colocated_inv_K),
                "T_at_D_K": t_at_D,
                "T_at_D_plus_50um_K": t_at_D50,
                "T_at_D_plus_100um_K": t_at_D100,
                "haz_grad_50_K_per_um": haz_grad_50_K_per_um,
                "haz_grad_100_K_per_um": haz_grad_100_K_per_um,
                "vol_heat_fraction_below_D_pct": 100.0 * vol_leak_below_D,
                "total_abs_heat_fraction_below_D_pct": 100.0 * tot_leak_below_D,
                "best_section_um": float(best_sec),
                "solve_time_s": float(result["solve_time_s"]),
                "solver_call_s": solver_call_s,
                # Store profile down to 350 um for clean plotting
                "centerline_depth_um": [round(x, 2) for x in depths_um if x <= 355.0],
                "centerline_T_K": [round(t_centerline_K[i], 2) for i, x in enumerate(depths_um) if x <= 355.0],
            }
            if energy_diagnostics and "energy_diagnostics" in result:
                out["energy_diagnostics"] = result["energy_diagnostics"]
            return out
        finally:
            del source, solver
            gc.collect()
            self.wp.synchronize_device("cuda:0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Appendix B & Fig. 7 lightweight physics verification.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument(
        "--stage21-csv",
        type=str,
        default="pure-final/stage21_composite_parego8_train47/calibration_summary.csv",
    )
    parser.add_argument(
        "--aligned-csv",
        type=str,
        default="pure-final/stage22_surrogate_val12_results/ridge_aligned_train47.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="pure-final/stage23_appendix_physics_audit",
    )
    args = parser.parse_args()

    root = find_project_root(args.project_root)
    t47_map = _read_csv_map(root / "pure-final/data/splits/inner_train_47.csv")
    s21_map = _read_csv_map(root / args.stage21_csv)
    aln_map = _read_csv_map(root / args.aligned_csv)

    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = PhysicsAuditRunner(root)

    # ==========================================================================
    # AUDIT A: Domain Depth Independence (Lz=400 vs 800 um) + RK2 Energy Ledger
    # ==========================================================================
    print("=== AUDIT A: Lz = 400 vs. 800 um Domain Independence + RK2 Energy Ledger ===")
    audit_a_rows = []
    audit_a_detail = {}
    for cid in REP_CASES:
        trow = {k: (float(v) if k in ("P_W", "V_mm_s", "W_um", "D_um", "p", "q") else v) for k, v in t47_map[cid].items()}
        r21 = s21_map[cid]
        prm = {
            "eta": float(r21["eta"]),
            "chi": float(r21["chi"]),
            "H_um": float(r21["H_um"]),
            "kappa_v": float(r21["kappa_v"]),
        }
        res400 = runner.run_single(trow, prm, lz_um=400.0, depth_kernel="taper_power", kernel_param=1.5, energy_diagnostics=True)
        res800 = runner.run_single(trow, prm, lz_um=800.0, depth_kernel="taper_power", kernel_param=1.5, energy_diagnostics=True)
        audit_a_detail[cid] = {"lz400": res400, "lz800": res800}

        ed400 = res400.get("energy_diagnostics", {})
        ed800 = res800.get("energy_diagnostics", {})
        row_a = {
            "case_id": cid,
            "W_400_um": round(res400["W_pred_um"], 3),
            "W_800_um": round(res800["W_pred_um"], 3),
            "dW_um": round(res400["W_pred_um"] - res800["W_pred_um"], 4),
            "D_400_um": round(res400["D_pred_um"], 3),
            "D_800_um": round(res800["D_pred_um"], 3),
            "dD_um": round(res400["D_pred_um"] - res800["D_pred_um"], 4),
            "dProf_pct": round(res400["errProf_pct"] - res800["errProf_pct"], 4),
            "dT_cell_K": round(res400["T_cell_K"] - res800["T_cell_K"], 3),
            "dT_surf_K": round(res400["T_surf_K"] - res800["T_surf_K"], 3),
            "solve_400_s": round(res400["solve_time_s"], 3),
            "solve_800_s": round(res800["solve_time_s"], 3),
            "speedup_800_over_400": round(res800["solve_time_s"] / max(res400["solve_time_s"], 1e-6), 2),
            "energy_400_rel_err": ed400.get("relative_closure_error", ed400.get("relative_error")),
            "energy_800_rel_err": ed800.get("relative_closure_error", ed800.get("relative_error")),
        }
        audit_a_rows.append(row_a)
        print(
            f"  {cid:10s} | dW={row_a['dW_um']:+.4f} um, dD={row_a['dD_um']:+.4f} um, "
            f"dTc={row_a['dT_cell_K']:+.2f} K, speedup={row_a['speedup_800_over_400']:.2f}x | "
            f"E_rel400={row_a['energy_400_rel_err']}, E_rel800={row_a['energy_800_rel_err']}"
        )

    # ==========================================================================
    # AUDIT B: Finite-Depth `taper_power:1.5` vs Matched-Mean-Depth Exponential Tail
    # ==========================================================================
    print("\n=== AUDIT B (Fig. 7): Finite-Depth taper_power:1.5 vs Matched-Mean-Depth Exponential Tail ===")
    audit_b_rows = []
    audit_b_detail = {}
    for cid in REP_CASES:
        trow = {k: (float(v) if k in ("P_W", "V_mm_s", "W_um", "D_um", "p", "q") else v) for k, v in t47_map[cid].items()}
        r21 = s21_map[cid]
        h_taper = float(r21["H_um"])
        # Exact mean penetration depth of taper_power(beta=1.5) is H / (1.5 + 2) = H / 3.5.
        # Match mean penetration depth with Beer-Lambert exponential truncated at 5*ell:
        ell_exp = h_taper / 3.5
        h_exp = min(345.0, 5.0 * ell_exp)

        res_taper = audit_a_detail[cid]["lz800"]
        prm_exp = {
            "eta": float(r21["eta"]),
            "chi": float(r21["chi"]),
            "H_um": h_exp,
            "kappa_v": float(r21["kappa_v"]),
        }
        res_exp = runner.run_single(trow, prm_exp, lz_um=800.0, depth_kernel="trunc_exp", kernel_param=5.0, energy_diagnostics=True)
        vol_leak_below_Htaper_exp = 100.0 * analytical_volumetric_tail_fraction(h_taper, h_exp, "trunc_exp", 5.0)

        audit_b_detail[cid] = {
            "taper_power_1p5_lz800": res_taper,
            "matched_exp_5ell_lz800": res_exp,
            "H_taper_um": h_taper,
            "ell_exp_um": ell_exp,
            "H_exp_5ell_um": h_exp,
            "exp_vol_heat_fraction_below_H_taper_pct": vol_leak_below_Htaper_exp,
        }
        row_b = {
            "case_id": cid,
            "H_taper_um": round(h_taper, 2),
            "H_exp_5ell_um": round(h_exp, 2),
            "taper_D_um": round(res_taper["D_pred_um"], 2),
            "exp_D_um": round(res_exp["D_pred_um"], 2),
            "taper_errProf_pct": round(res_taper["errProf_pct"], 2),
            "exp_errProf_pct": round(res_exp["errProf_pct"], 2),
            "taper_vol_leak_below_D_pct": round(res_taper["vol_heat_fraction_below_D_pct"], 2),
            "exp_vol_leak_below_D_pct": round(res_exp["vol_heat_fraction_below_D_pct"], 2),
            "taper_vol_leak_below_H_pct": 0.0,
            "exp_vol_leak_below_H_pct": round(vol_leak_below_Htaper_exp, 2),
            "taper_T_D_plus_100um_K": round(res_taper["T_at_D_plus_100um_K"], 1),
            "exp_T_D_plus_100um_K": round(res_exp["T_at_D_plus_100um_K"], 1),
            "taper_haz_grad_100_K_um": round(res_taper["haz_grad_100_K_per_um"], 2),
            "exp_haz_grad_100_K_um": round(res_exp["haz_grad_100_K_per_um"], 2),
        }
        audit_b_rows.append(row_b)
        print(
            f"  {cid:10s} | vol leak (>D): taper={row_b['taper_vol_leak_below_D_pct']:.2f}% vs exp={row_b['exp_vol_leak_below_D_pct']:.2f}% | "
            f"vol leak (>H_taper): taper=0.00% vs exp={row_b['exp_vol_leak_below_H_pct']:.2f}% | "
            f"T(D+100um): taper={row_b['taper_T_D_plus_100um_K']}K vs exp={row_b['exp_T_D_plus_100um_K']}K"
        )

    # ==========================================================================
    # AUDIT C: Co-located Vertical Temperature Profile on Flagged P300 Cases
    # ==========================================================================
    print("\n=== AUDIT C: Co-Located Centerline Vertical T(z) Check on P300_V1700 & P300_V2300 ===")
    audit_c_rows = []
    audit_c_detail = {}
    for cid in FLAGGED_CASES:
        trow = {k: (float(v) if k in ("P_W", "V_mm_s", "W_um", "D_um", "p", "q") else v) for k, v in t47_map[cid].items()}
        audit_c_detail[cid] = {}
        for label, src_map in (("Stage21_raw", s21_map), ("Stage22_M2_aligned", aln_map)):
            rm = src_map[cid]
            prm = {
                "eta": float(rm["eta"]),
                "chi": float(rm["chi"]),
                "H_um": float(rm["H_um"]),
                "kappa_v": float(rm["kappa_v"]),
            }
            res = runner.run_single(trow, prm, lz_um=400.0, depth_kernel="taper_power", kernel_param=1.5, energy_diagnostics=False)
            audit_c_detail[cid][label] = res
            row_c = {
                "case_id": cid,
                "variant": label,
                "errW_pct": round(res["errW_pct"], 2),
                "errD_pct": round(res["errD_pct"], 2),
                "errProf_pct": round(res["errProf_pct"], 2),
                "global_T_cell_K": round(res["T_cell_K"], 1),
                "global_T_surf_K": round(res["T_surf_K"], 1),
                "global_inversion_K": round(res["global_inversion_K"], 1),
                "colocated_face_T_K": round(res["section_centerline_face_T_K"], 1),
                "colocated_sub_max_T_K": round(res["section_centerline_sub_max_T_K"], 1),
                "colocated_sub_depth_um": round(res["section_centerline_sub_max_depth_um"], 1),
                "colocated_inversion_K": round(res["section_colocated_inversion_K"], 1),
            }
            audit_c_rows.append(row_c)
            print(
                f"  {cid:10s} [{label:18s}] | eW={row_c['errW_pct']:+5.2f}%, eD={row_c['errD_pct']:+5.2f}%, prof={row_c['errProf_pct']:5.2f}% | "
                f"global_inv={row_c['global_inversion_K']:+6.1f}K | "
                f"colocated_inv={row_c['colocated_inversion_K']:+6.1f}K (face={row_c['colocated_face_T_K']}K vs max@{row_c['colocated_sub_depth_um']}um={row_c['colocated_sub_max_T_K']}K)"
            )

    # Save all CSVs + master JSON
    for fname, rows in [
        ("audit_a_domain_energy.csv", audit_a_rows),
        ("audit_b_finite_vs_exp_tail.csv", audit_b_rows),
        ("audit_c_p300_colocated_profiles.csv", audit_c_rows),
    ]:
        with (out_dir / fname).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    (out_dir / "appendix_physics_audit.json").write_text(
        json.dumps(
            _native(
                {
                    "audit_a_summary": audit_a_rows,
                    "audit_b_summary": audit_b_rows,
                    "audit_c_summary": audit_c_rows,
                    "audit_a_detail": audit_a_detail,
                    "audit_b_detail": audit_b_detail,
                    "audit_c_detail": audit_c_detail,
                }
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nAll Appendix B & Fig. 7 physics audits saved to: {out_dir}")


if __name__ == "__main__":
    main()
