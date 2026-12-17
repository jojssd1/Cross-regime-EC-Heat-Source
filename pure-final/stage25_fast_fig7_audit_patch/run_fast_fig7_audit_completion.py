"""Fast Fig. 7 & Appendix B Completion Script (~15-20 s GPU total).

Completes Audit A (Lz = 400 vs 800 um domain-depth independence) and Audit B
(Finite-depth taper_power:1.5 vs matched-mean-depth exponential tail trunc_exp:5.0
at Lz = 800 um) for the two transition-regime representative cases:
    - P200_V1700 (mid-transition, chi = 0.3602 -> 64% volumetric channel)
    - P500_V2600 (deep-transition, chi = 0.0500 -> 95% volumetric channel)

Runs with `energy_diagnostics=False` (~15-20 s total on RTX 3090 for all 6 runs),
then merges seamlessly with the existing `P150_V2900` (including its full RK2 energy
ledger) and Audit C (`P300_V1700`, `P300_V2300`) from `stage23_appendix_physics_audit/`
into a single complete directory `pure-final/stage23_appendix_physics_audit_complete/`.

Usage (from project root):
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run --no-capture-output -n pytorch-gpu python -B stage25_fast_fig7_audit_patch/run_fast_fig7_audit_completion.py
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


TARGET_CASES = ("P200_V1700", "P500_V2600")
ORDERED_REP_CASES = ("P150_V2900", "P200_V1700", "P500_V2600")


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


def _extract_rel_energy_err(ed: dict[str, Any] | None) -> float | None:
    if not ed:
        return None
    for k in ("energy_balance_residual_relative", "relative_closure_error", "relative_error"):
        if k in ed and ed[k] is not None:
            return float(ed[k])
    return None


def _build_row_a(cid: str, res400: dict[str, Any], res800: dict[str, Any]) -> dict[str, Any]:
    e400 = _extract_rel_energy_err(res400.get("energy_diagnostics"))
    e800 = _extract_rel_energy_err(res800.get("energy_diagnostics"))
    return {
        "case_id": cid,
        "W_400_um": round(float(res400["W_pred_um"]), 3),
        "W_800_um": round(float(res800["W_pred_um"]), 3),
        "dW_um": round(float(res400["W_pred_um"]) - float(res800["W_pred_um"]), 4),
        "D_400_um": round(float(res400["D_pred_um"]), 3),
        "D_800_um": round(float(res800["D_pred_um"]), 3),
        "dD_um": round(float(res400["D_pred_um"]) - float(res800["D_pred_um"]), 4),
        "dProf_pct": round(float(res400["errProf_pct"]) - float(res800["errProf_pct"]), 4),
        "dT_cell_K": round(float(res400["T_cell_K"]) - float(res800["T_cell_K"]), 3),
        "dT_surf_K": round(float(res400["T_surf_K"]) - float(res800["T_surf_K"]), 3),
        "solve_400_s": round(float(res400["solve_time_s"]), 3),
        "solve_800_s": round(float(res800["solve_time_s"]), 3),
        "speedup_800_over_400": round(
            float(res800["solve_time_s"]) / max(float(res400["solve_time_s"]), 1e-6), 2
        ),
        "energy_400_rel_err": e400,
        "energy_800_rel_err": e800,
        "energy_audit_enabled": (e400 is not None and e800 is not None),
    }


def _build_row_b(
    cid: str,
    res_taper: dict[str, Any],
    res_exp: dict[str, Any],
    h_taper: float,
    h_exp: float,
    exp_vol_leak_below_H_pct: float,
) -> dict[str, Any]:
    chi = float(res_taper["params"]["chi"])
    return {
        "case_id": cid,
        "chi": round(chi, 4),
        "vol_channel_share_pct": round(100.0 * (1.0 - chi), 1),
        "H_taper_um": round(float(h_taper), 2),
        "H_exp_5ell_um": round(float(h_exp), 2),
        "taper_D_um": round(float(res_taper["D_pred_um"]), 2),
        "exp_D_um": round(float(res_exp["D_pred_um"]), 2),
        "taper_errProf_pct": round(float(res_taper["errProf_pct"]), 2),
        "exp_errProf_pct": round(float(res_exp["errProf_pct"]), 2),
        "taper_vol_leak_below_D_pct": round(float(res_taper["vol_heat_fraction_below_D_pct"]), 2),
        "exp_vol_leak_below_D_pct": round(float(res_exp["vol_heat_fraction_below_D_pct"]), 2),
        "taper_vol_leak_below_H_pct": 0.0,
        "exp_vol_leak_below_H_pct": round(float(exp_vol_leak_below_H_pct), 2),
        "taper_T_D_plus_50um_K": round(float(res_taper["T_at_D_plus_50um_K"]), 1),
        "exp_T_D_plus_50um_K": round(float(res_exp["T_at_D_plus_50um_K"]), 1),
        "taper_T_D_plus_100um_K": round(float(res_taper["T_at_D_plus_100um_K"]), 1),
        "exp_T_D_plus_100um_K": round(float(res_exp["T_at_D_plus_100um_K"]), 1),
        "taper_haz_grad_100_K_um": round(float(res_taper["haz_grad_100_K_per_um"]), 2),
        "exp_haz_grad_100_K_um": round(float(res_exp["haz_grad_100_K_per_um"]), 2),
    }


class FastPhysicsAuditRunner:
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
        energy_diagnostics: bool = False,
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

            d_arr = np.asarray(depths_um, dtype=float)
            t_arr = np.asarray(t_centerline_K, dtype=float)
            t_at_D = float(np.interp(d, d_arr, t_arr))
            t_at_D50 = float(np.interp(min(lz_um - 5.0, d + 50.0), d_arr, t_arr))
            t_at_D100 = float(np.interp(min(lz_um - 5.0, d + 100.0), d_arr, t_arr))
            haz_grad_50 = (t_at_D - t_at_D50) / 50.0
            haz_grad_100 = (t_at_D - t_at_D100) / 100.0

            vol_leak_below_D = analytical_volumetric_tail_fraction(
                d, float(params["H_um"]), depth_kernel, kernel_param
            )
            tot_leak_below_D = (1.0 - float(params["chi"])) * vol_leak_below_D

            # Save vertical profile down to 455 um so deep-transition P500_V2600 reaches 300 K cleanly
            max_save_d = 455.0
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
                "haz_grad_50_K_per_um": haz_grad_50,
                "haz_grad_100_K_per_um": haz_grad_100,
                "vol_heat_fraction_below_D_pct": 100.0 * vol_leak_below_D,
                "total_abs_heat_fraction_below_D_pct": 100.0 * tot_leak_below_D,
                "best_section_um": float(best_sec),
                "solve_time_s": float(result["solve_time_s"]),
                "solver_call_s": solver_call_s,
                "centerline_depth_um": [round(x, 2) for x in depths_um if x <= max_save_d],
                "centerline_T_K": [round(t_centerline_K[i], 2) for i, x in enumerate(depths_um) if x <= max_save_d],
            }
            if energy_diagnostics and "energy_diagnostics" in result:
                out["energy_diagnostics"] = result["energy_diagnostics"]
            return out
        finally:
            del source, solver
            gc.collect()
            self.wp.synchronize_device("cuda:0")


def merge_and_save_complete_audit(
    existing_json: dict[str, Any] | None,
    new_a_detail: dict[str, Any],
    new_b_detail: dict[str, Any],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge existing P150_V2900 (+ RK2 energy) & Audit C with newly computed transition cases."""
    merged_a_detail: dict[str, Any] = {}
    merged_b_detail: dict[str, Any] = {}
    merged_c_detail: dict[str, Any] = {}
    merged_c_summary: list[dict[str, Any]] = []

    if existing_json:
        merged_a_detail.update(existing_json.get("audit_a_detail", {}))
        merged_b_detail.update(existing_json.get("audit_b_detail", {}))
        merged_c_detail.update(existing_json.get("audit_c_detail", {}))
        merged_c_summary = list(existing_json.get("audit_c_summary", []))

    merged_a_detail.update(new_a_detail)
    merged_b_detail.update(new_b_detail)

    # Rebuild summary tables in canonical order: P150_V2900 -> P200_V1700 -> P500_V2600
    ordered_ids = [c for c in ORDERED_REP_CASES if c in merged_a_detail] + [
        c for c in merged_a_detail if c not in ORDERED_REP_CASES
    ]
    rows_a = [
        _build_row_a(cid, merged_a_detail[cid]["lz400"], merged_a_detail[cid]["lz800"])
        for cid in ordered_ids
    ]
    rows_b = []
    for cid in ordered_ids:
        if cid not in merged_b_detail:
            continue
        bd = merged_b_detail[cid]
        rows_b.append(
            _build_row_b(
                cid,
                bd["taper_power_1p5_lz800"],
                bd["matched_exp_5ell_lz800"],
                bd["H_taper_um"],
                bd["H_exp_5ell_um"],
                bd["exp_vol_heat_fraction_below_H_taper_pct"],
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("audit_a_domain_energy.csv", rows_a),
        ("audit_b_finite_vs_exp_tail.csv", rows_b),
        ("audit_c_p300_colocated_profiles.csv", merged_c_summary),
    ]:
        if rows:
            with (out_dir / fname).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    (out_dir / "appendix_physics_audit_complete.json").write_text(
        json.dumps(
            _native(
                {
                    "audit_a_summary": rows_a,
                    "audit_b_summary": rows_b,
                    "audit_c_summary": merged_c_summary,
                    "audit_a_detail": merged_a_detail,
                    "audit_b_detail": merged_b_detail,
                    "audit_c_detail": merged_c_detail,
                }
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return rows_a, rows_b, merged_c_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Fig. 7 & Appendix B completion for P200_V1700 & P500_V2600.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument(
        "--stage21-csv",
        type=str,
        default="pure-final/stage21_composite_parego8_train47/calibration_summary.csv",
    )
    parser.add_argument(
        "--existing-audit-json",
        type=str,
        default="pure-final/stage23_appendix_physics_audit/appendix_physics_audit.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="pure-final/stage23_appendix_physics_audit_complete",
    )
    parser.add_argument("--cases", type=str, nargs="+", default=list(TARGET_CASES))
    args = parser.parse_args()

    root = find_project_root(args.project_root)
    t47_map = _read_csv_map(root / "pure-final/data/splits/inner_train_47.csv")
    s21_map = _read_csv_map(root / args.stage21_csv)

    existing_p = Path(args.existing_audit_json)
    if not existing_p.is_absolute():
        existing_p = (root / existing_p).resolve()
    existing_json = json.loads(existing_p.read_text(encoding="utf-8")) if existing_p.exists() else None
    if existing_json is not None:
        print(f"Loaded existing audit baseline from {existing_p} (preserving P150_V2900 RK2 ledger & Audit C).")
    else:
        print(f"Warning: {existing_p} not found; will output only newly computed cases.")

    runner = FastPhysicsAuditRunner(root)
    new_a_detail: dict[str, Any] = {}
    new_b_detail: dict[str, Any] = {}
    t_total = time.perf_counter()

    for cid in args.cases:
        trow = {
            k: (float(v) if k in ("P_W", "V_mm_s", "W_um", "D_um", "p", "q") else v)
            for k, v in t47_map[cid].items()
        }
        r21 = s21_map[cid]
        h_taper = float(r21["H_um"])
        prm = {
            "eta": float(r21["eta"]),
            "chi": float(r21["chi"]),
            "H_um": h_taper,
            "kappa_v": float(r21["kappa_v"]),
        }
        print(f"\n>>> Running fast domain-depth & tail-cutoff audit (energy_diagnostics=False): {cid}")
        res400 = runner.run_single(trow, prm, lz_um=400.0, depth_kernel="taper_power", kernel_param=1.5, energy_diagnostics=False)
        res800 = runner.run_single(trow, prm, lz_um=800.0, depth_kernel="taper_power", kernel_param=1.5, energy_diagnostics=False)
        new_a_detail[cid] = {"lz400": res400, "lz800": res800}

        ell_exp = h_taper / 3.5
        h_exp = min(345.0, 5.0 * ell_exp)
        prm_exp = {**prm, "H_um": h_exp}
        res_exp = runner.run_single(trow, prm_exp, lz_um=800.0, depth_kernel="trunc_exp", kernel_param=5.0, energy_diagnostics=False)
        vol_leak_below_Htaper_exp = 100.0 * analytical_volumetric_tail_fraction(h_taper, h_exp, "trunc_exp", 5.0)
        new_b_detail[cid] = {
            "taper_power_1p5_lz800": res800,
            "matched_exp_5ell_lz800": res_exp,
            "H_taper_um": h_taper,
            "ell_exp_um": ell_exp,
            "H_exp_5ell_um": h_exp,
            "exp_vol_heat_fraction_below_H_taper_pct": vol_leak_below_Htaper_exp,
        }
        print(
            f"  [Audit A] {cid:10s}: dW={res400['W_pred_um']-res800['W_pred_um']:+.4f} um, "
            f"dD={res400['D_pred_um']-res800['D_pred_um']:+.4f} um, "
            f"dTc={res400['T_cell_K']-res800['T_cell_K']:+.2f} K | "
            f"t400={res400['solve_time_s']:.2f}s vs t800={res800['solve_time_s']:.2f}s ({res800['solve_time_s']/res400['solve_time_s']:.2f}x)"
        )
        print(
            f"  [Audit B] {cid:10s}: taper D={res800['D_pred_um']:.2f}um (prof={res800['errProf_pct']:.2f}%) vs "
            f"exp D={res_exp['D_pred_um']:.2f}um (prof={res_exp['errProf_pct']:.2f}%) | "
            f"T(D+100um): taper={res800['T_at_D_plus_100um_K']:.1f}K vs exp={res_exp['T_at_D_plus_100um_K']:.1f}K"
        )

    out_dir = (root / args.out_dir).resolve()
    rows_a, rows_b, _ = merge_and_save_complete_audit(existing_json, new_a_detail, new_b_detail, out_dir)
    print(f"\nCOMPLETED fast transition-regime audit & merged all 3 representative cases in {time.perf_counter() - t_total:.2f} s!")
    print(f"Complete merged outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
