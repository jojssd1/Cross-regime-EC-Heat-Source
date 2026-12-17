"""Composite Forward-Physics GP Calibration Runner (Option 1 over V2-Final).

Uses the exact frozen V2-Final heat source (`taper_power:1.5`, r0=28.9025 um)
and WarpThermalSolver, replacing black-box ParEGO with Composite Forward-Physics
GP Inversion (8 smooth forward GPs + antithetic MC-EI).

Usage (from project root LPBF_TC4_Meltpool_Transfer_Package/):
    # Mode A: Strict 1-variable A/B vs Stage 19 (exact same 8 initial points, budget=16)
    conda run --no-capture-output -n pytorch-gpu python -B v2_composite_bo_patch/run_composite_calibration.py --dataset train6 --init-mode parego8 --n-budget 16 --out-dir pure-final/stage20_composite_parego8_train6

    # Mode B (Recommended fastest): 5-point orthogonal simplex + Composite GP (budget=14)
    conda run --no-capture-output -n pytorch-gpu python -B v2_composite_bo_patch/run_composite_calibration.py --dataset train6 --init-mode simplex5 --n-budget 14 --out-dir pure-final/stage20_composite_simplex5_train6

    # Mode C: Full 47-case production calibration with resumable early stopping (~15-18 min!)
    conda run --no-capture-output -n pytorch-gpu python -B v2_composite_bo_patch/run_composite_calibration.py --dataset train47 --init-mode simplex5 --n-budget 16 --early-stop-score 0.70 --resume --out-dir pure-final/stage20_composite_train47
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

from composite_forward_optimizer import optimize_case_composite
from contour_metrics_final import (
    area_fill_factor,
    contour_points_um,
    shape_error,
    target_area_fill_factor,
    transverse_section_metrics,
)
from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal
from pilot_optimizer_final import (
    DEFAULT_COUPLED_I_SCALE,
    DEFAULT_COUPLED_Q_SCALE,
    DEFAULT_Q_SURF_CAP,
    DEFAULT_VOL_LINE_CAP,
    build_case_bounds_final,
    _native,
)


ALLOWED_DATASETS = {
    "train6": "pure-final/stage15_warm_cold_pilot/inputs/targets_train6.csv",
    "train47": "pure-final/data/splits/inner_train_47.csv",
    "val12": "pure-final/data/splits/inner_validation_12.csv",
}


def find_project_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).resolve()
    for cand in [Path.cwd(), PATCH_DIR.parent, PATCH_DIR]:
        if (cand / "Solver_runner/Solver/warp_solver.py").exists():
            return cand.resolve()
    raise FileNotFoundError(
        "Cannot locate Solver_runner/Solver/warp_solver.py; pass --project-root explicitly."
    )


def choose_safe_lz_um(h_max_um: float, base_lz_um: float = 400.0, min_buffer_um: float = 160.0) -> float:
    needed = float(h_max_um) + float(min_buffer_um)
    if needed <= float(base_lz_um):
        return float(base_lz_um)
    return float(math.ceil(needed / 50.0) * 50.0)


class WarpEvaluatorFinal:
    """Frozen production Warp evaluator using FiniteDepthDualChannelSourceFinal."""

    def __init__(
        self,
        project_root: Path,
        *,
        depth_kernel: str = "taper_power",
        kernel_param: float = 1.5,
        r_surface_um: float = 28.9025,
        base_lz_um: float = 400.0,
    ) -> None:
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
        self.depth_kernel = str(depth_kernel)
        self.kernel_param = float(kernel_param)
        self.r_surface_um = float(r_surface_um)
        self.base_lz_um = float(base_lz_um)

    def evaluate(
        self,
        row: dict[str, Any],
        params: dict[str, float],
        *,
        domain_lz_um: float | None = None,
        energy_diagnostics: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        source, solver = None, None
        run_started = None
        solver_call_seconds = None
        lz_um = float(self.base_lz_um if domain_lz_um is None else domain_lz_um)
        domain_um = [
            float(self.numerics["domain_um"][0]),
            float(self.numerics["domain_um"][1]),
            lz_um,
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
                    "depth_kernel": self.depth_kernel,
                    "kernel_param": self.kernel_param,
                },
            }
            grid_um = float(self.numerics["grid_um"])
            spacing = grid_um * 1e-6
            shape = [int(round(dim / grid_um)) for dim in domain_um]
            source = FiniteDepthDualChannelSourceFinal(
                float(row["P_W"]), config, spacing, spacing, spacing, *shape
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
            run_started = time.perf_counter()
            result = solver.run_simulation(
                speed_mm_s=float(row["V_mm_s"]),
                scan_length_um=self.numerics["scan_length_um"],
                dt_us=self.numerics["dt_us"],
                substeps=self.numerics["substeps"],
                energy_diagnostics=bool(energy_diagnostics),
                temperature_diagnostics=True,
            )
            solver_call_seconds = time.perf_counter() - run_started

            sections = []
            for j, distance in enumerate(solver.section_distances):
                envelope = transverse_section_metrics(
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
                sections.append((distance, envelope))
            section, best = max(sections, key=lambda x: x[1]["D_um"])
            w, d = float(best["W_surface_um"]), float(best["D_um"])
            if w <= 0.0 or d <= 0.0:
                raise ValueError("No nonzero solidus melt envelope")

            e_w = 100.0 * (w / float(row["W_um"]) - 1.0)
            e_d = 100.0 * (d / float(row["D_um"]) - 1.0)
            contour = shape_error(
                best["profile_depth_um"], best["profile_width_um"], row, d_sim_um=d
            )
            fill_sim = area_fill_factor(best)
            fill_exp = target_area_fill_factor(float(row["p"]), float(row["q"]))
            t_cell = float(result["max_cell_T_K"])
            t_surf = float(result["max_surface_T_K"])

            out = {
                "status": "complete",
                "case_id": row["case_id"],
                "source_model": FiniteDepthDualChannelSourceFinal.model_id,
                "depth_kernel": self.depth_kernel,
                "kernel_param": self.kernel_param,
                "r_surface_um": self.r_surface_um,
                "domain_um": domain_um,
                "criterion": "solidus",
                "criterion_T_K": float(self.material.T_solidus),
                "params": config["predicted_at_this_case"],
                "surface_peak_flux_GW_m2": source.surface_peak_flux_GW_m2(),
                "volume_line_intensity_GW_s05_m2": source.volume_line_intensity_GW_s05_m2(float(row["V_mm_s"])),
                "W_pred_um": w,
                "D_pred_um": d,
                "W_target_um": float(row["W_um"]),
                "D_target_um": float(row["D_um"]),
                "W_error_pct": e_w,
                "D_error_pct": e_d,
                "contour_profile_error_pct": contour,
                "area_fill_sim": fill_sim,
                "area_fill_target": fill_exp,
                "objectives": [abs(e_w), abs(e_d), contour],
                "max_cell_T_K": t_cell,
                "max_surface_T_K": t_surf,
                "subsurface_inversion_K": t_cell - t_surf,
                "guard_band_reached": max(t_cell, t_surf)
                > float(self.production_profile["diagnostic_guard_start_K"]),
                "best_section_um": float(section),
                "solve_time_s": float(result["solve_time_s"]),
                "solver_call_seconds": solver_call_seconds,
                "case_total_seconds": time.perf_counter() - started,
                "profile": best,
                "contour_y_depth_um": contour_points_um(best),
            }
            if energy_diagnostics and "energy_diagnostics" in result:
                out["energy_diagnostics"] = result["energy_diagnostics"]
            return out
        except Exception as exc:
            return {
                "status": "failed",
                "case_id": row["case_id"],
                "params": {k: float(params[k]) for k in params},
                "error_type": type(exc).__name__,
                "error": str(exc),
                "solver_call_seconds": (
                    solver_call_seconds
                    if solver_call_seconds is not None
                    else (time.perf_counter() - run_started if run_started is not None else None)
                ),
                "case_total_seconds": time.perf_counter() - started,
            }
        finally:
            del source, solver
            gc.collect()
            self.wp.synchronize_device("cuda:0")


def _build_summary_row(cid: str, row: dict[str, Any], run_out: dict[str, Any], lz_um: float) -> dict[str, Any]:
    n_over_6000 = sum(
        1
        for h in run_out["history"]
        if h["status"] == "complete" and h["result"].get("guard_band_reached")
    )
    best = run_out["best"]
    if best is not None:
        br = best["result"]
        bp = best["params"]
        return {
            "case_id": cid,
            "P_W": float(row["P_W"]),
            "V_mm_s": float(row["V_mm_s"]),
            "init_mode": run_out["init_mode"],
            "domain_lz_um": lz_um,
            "best_joint_score": round(run_out["best_joint_score"], 4),
            "pass_all": run_out["first_all_threshold_hit_attempt"] is not None,
            "pass_double5": abs(br["W_error_pct"]) <= 5.0 and abs(br["D_error_pct"]) <= 5.0,
            "first_hit_eval": run_out["first_all_threshold_hit_attempt"],
            "early_stopped": bool(run_out.get("early_stopped", False)),
            "n_evals": run_out["n_evaluations"],
            "n_failed": run_out["n_failed"],
            "n_over_6000K": n_over_6000,
            "W_target_um": round(float(row["W_um"]), 2),
            "W_pred_um": round(br["W_pred_um"], 2),
            "D_target_um": round(float(row["D_um"]), 2),
            "D_pred_um": round(br["D_pred_um"], 2),
            "errW_pct": round(br["W_error_pct"], 2),
            "errD_pct": round(br["D_error_pct"], 2),
            "errProf_pct": round(br["contour_profile_error_pct"], 2),
            "fill_sim": round(br["area_fill_sim"], 3),
            "fill_target": round(br["area_fill_target"], 3),
            "eta": round(bp["eta"], 4),
            "chi": round(bp["chi"], 4),
            "H_um": round(bp["H_um"], 2),
            "kappa_v": round(bp["kappa_v"], 3),
            "q_surf_GW_m2": round(br["surface_peak_flux_GW_m2"], 2),
            "I_vol_GW_s05_m2": round(br["volume_line_intensity_GW_s05_m2"], 4),
            "T_cell_K": round(br["max_cell_T_K"], 1),
            "T_surf_K": round(br["max_surface_T_K"], 1),
            "inversion_K": round(br["subsurface_inversion_K"], 1),
            "best_over_6000K": bool(br["guard_band_reached"]),
            "elapsed_s": round(run_out["elapsed_total_seconds"], 2),
        }
    return {
        "case_id": cid,
        "P_W": float(row["P_W"]),
        "V_mm_s": float(row["V_mm_s"]),
        "init_mode": run_out["init_mode"],
        "domain_lz_um": lz_um,
        "best_joint_score": None,
        "pass_all": False,
        "pass_double5": False,
        "first_hit_eval": None,
        "early_stopped": False,
        "n_evals": run_out["n_evaluations"],
        "n_failed": run_out["n_failed"],
        "n_over_6000K": n_over_6000,
    }


def _write_summary_files(out_dir: Path, args: argparse.Namespace, summary_rows: list[dict[str, Any]]) -> None:
    if summary_rows:
        csv_path = out_dir / "calibration_summary.csv"
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        tmp_csv.replace(csv_path)

    n_done = len(summary_rows)
    n_pass = sum(1 for r in summary_rows if r.get("pass_all"))
    n_d5 = sum(1 for r in summary_rows if r.get("pass_double5"))
    n_best_hot = sum(1 for r in summary_rows if r.get("best_over_6000K"))
    n_fails = sum(int(r.get("n_failed", 0)) for r in summary_rows)
    n_hot_all = sum(int(r.get("n_over_6000K", 0)) for r in summary_rows)
    total_evals = sum(int(r.get("n_evals", 0)) for r in summary_rows)
    valid_rows = [r for r in summary_rows if r.get("best_joint_score") is not None]
    hits = [r["first_hit_eval"] for r in valid_rows if r.get("first_hit_eval") is not None]
    agg = {
        "n_cases_completed": n_done,
        "n_pass_all": n_pass,
        "pass_all_rate_pct": round(100.0 * n_pass / max(1, n_done), 2),
        "n_pass_double5": n_d5,
        "pass_double5_rate_pct": round(100.0 * n_d5 / max(1, n_done), 2),
        "mean_first_hit_eval": round(float(np.mean(hits)), 2) if hits else None,
        "median_first_hit_eval": round(float(np.median(hits)), 2) if hits else None,
        "total_evals": total_evals,
        "mean_evals_per_case": round(total_evals / max(1, n_done), 2),
        "n_best_over_6000K": n_best_hot,
        "total_failed_evals": n_fails,
        "total_evals_over_6000K": n_hot_all,
        "mean_abs_errW_pct": round(float(np.mean([abs(r["errW_pct"]) for r in valid_rows])), 2) if valid_rows else None,
        "mean_abs_errD_pct": round(float(np.mean([abs(r["errD_pct"]) for r in valid_rows])), 2) if valid_rows else None,
        "mean_errProf_pct": round(float(np.mean([r["errProf_pct"] for r in valid_rows])), 2) if valid_rows else None,
        "total_elapsed_s": round(float(sum(r.get("elapsed_s", 0.0) for r in valid_rows)), 2),
    }
    sum_json = out_dir / "summary.json"
    tmp_json = sum_json.with_suffix(".json.tmp")
    tmp_json.write_text(
        json.dumps(_native({"args": vars(args), "aggregate": agg, "rows": summary_rows}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_json.replace(sum_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Composite Forward-Physics GP calibration runner (Option 1).")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--dataset", type=str, choices=tuple(ALLOWED_DATASETS.keys()), default="train6")
    parser.add_argument("--cases", type=str, nargs="*", default=None)
    parser.add_argument("--out-dir", type=str, default="pure-final/stage20_composite_simplex5_train6")
    parser.add_argument("--init-mode", type=str, choices=("simplex5", "parego8"), default="simplex5")
    parser.add_argument("--n-budget", type=int, default=14, help="Max evaluations per case (default 14 for simplex5)")
    parser.add_argument("--early-stop-score", type=float, default=None, help="Optional early stop S threshold (e.g. 0.70)")
    parser.add_argument("--n-mc", type=int, default=32, help="Antithetic MC samples for Composite EI")
    parser.add_argument("--r-surface-um", type=float, default=28.9025)
    parser.add_argument("--domain-lz-um", type=float, default=400.0)
    parser.add_argument("--q-surf-cap", type=float, default=DEFAULT_Q_SURF_CAP)
    parser.add_argument("--vol-line-cap", type=float, default=DEFAULT_VOL_LINE_CAP)
    parser.add_argument("--coupled-q-scale", type=float, default=DEFAULT_COUPLED_Q_SCALE)
    parser.add_argument("--coupled-i-scale", type=float, default=DEFAULT_COUPLED_I_SCALE)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit-energy-best", action="store_true")
    parser.add_argument("--auto-rerun-budget24", action="store_true", help="Automatically rerun any case that fails the 3 gates at n_budget with budget=24 (same protocol as Stage 21 P150_V2600)")
    args = parser.parse_args()

    root = find_project_root(args.project_root)
    csv_rel = ALLOWED_DATASETS[args.dataset]
    with (root / csv_rel).open(encoding="utf-8-sig", newline="") as f:
        all_cases = list(csv.DictReader(f))

    if args.cases:
        wanted = set(args.cases)
        selected_cases = [r for r in all_cases if r["case_id"] in wanted]
        if not selected_cases:
            raise ValueError(f"No matching case_ids in {csv_rel} for {args.cases}")
    else:
        selected_cases = all_cases

    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    evaluator = WarpEvaluatorFinal(
        root,
        depth_kernel="taper_power",
        kernel_param=1.5,
        r_surface_um=args.r_surface_um,
        base_lz_um=args.domain_lz_um,
    )

    summary_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(selected_cases, 1):
        cid = row["case_id"]
        p_w, v_mms = float(row["P_W"]), float(row["V_mm_s"])
        target_dict = {
            "W_um": float(row["W_um"]),
            "D_um": float(row["D_um"]),
            "p": float(row["p"]),
            "q": float(row["q"]),
        }
        bnds = build_case_bounds_final(p_w, v_mms, depth_kernel="taper_power", r_surface_um=args.r_surface_um)
        safe_lz = choose_safe_lz_um(bnds["H_um"][1], base_lz_um=args.domain_lz_um)
        case_json = cases_dir / f"{cid}_composite_{args.init_mode}_seed{args.seed}.json"

        if args.resume and case_json.exists():
            try:
                existing = json.loads(case_json.read_text(encoding="utf-8"))
                done_ok = existing.get("best") is not None and (
                    existing.get("n_evaluations") == args.n_budget or existing.get("early_stopped")
                )
                if done_ok:
                    s_row = _build_summary_row(cid, row, existing, safe_lz)
                    summary_rows.append(s_row)
                    print(f"[{idx:02d}/{len(selected_cases):02d}] RESUMED {cid}: S={s_row['best_joint_score']} (hit#{s_row['first_hit_eval']}, evals={s_row['n_evals']})")
                    continue
            except Exception:
                pass

        print(
            f"\n[{idx:02d}/{len(selected_cases):02d}] Running Composite Forward-GP ({args.init_mode}): {cid} "
            f"(P={p_w:.0f}W, V={v_mms:.0f}mm/s, Lz={safe_lz:.0f}um, max_budget={args.n_budget})"
        )
        run_out = optimize_case_composite(
            evaluator=lambda prm, _r=row, _lz=safe_lz: evaluator.evaluate(_r, prm, domain_lz_um=_lz),
            power_w=p_w,
            speed_mm_s=v_mms,
            target=target_dict,
            depth_kernel="taper_power",
            r_surface_um=args.r_surface_um,
            q_surf_cap_GW_m2=args.q_surf_cap,
            vol_line_cap_GW_s05_m2=args.vol_line_cap,
            coupled_q_scale=args.coupled_q_scale,
            coupled_i_scale=args.coupled_i_scale,
            seed=args.seed,
            init_mode=args.init_mode,
            n_budget=args.n_budget,
            early_stop_score=args.early_stop_score,
            n_mc=args.n_mc,
        )
        if (
            args.auto_rerun_budget24
            and args.n_budget < 24
            and run_out["first_all_threshold_hit_attempt"] is None
        ):
            print(f"    [AUTO-RERUN] {cid} did not pass all 3 gates within {args.n_budget} evals -> rerunning with budget=24 (Stage 21 protocol)...")
            orig_dir = out_dir / "budget16_original" / "cases"
            orig_dir.mkdir(parents=True, exist_ok=True)
            (orig_dir / case_json.name).write_text(
                json.dumps(_native(run_out), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            run_out = optimize_case_composite(
                evaluator=lambda prm, _r=row, _lz=safe_lz: evaluator.evaluate(_r, prm, domain_lz_um=_lz),
                power_w=p_w,
                speed_mm_s=v_mms,
                target=target_dict,
                depth_kernel="taper_power",
                r_surface_um=args.r_surface_um,
                q_surf_cap_GW_m2=args.q_surf_cap,
                vol_line_cap_GW_s05_m2=args.vol_line_cap,
                coupled_q_scale=args.coupled_q_scale,
                coupled_i_scale=args.coupled_i_scale,
                seed=args.seed,
                init_mode=args.init_mode,
                n_budget=24,
                early_stop_score=args.early_stop_score,
                n_mc=args.n_mc,
            )
            run_out["auto_rerun_budget24"] = True

        if args.audit_energy_best and run_out["best"] is not None:
            run_out["energy_audit_best"] = evaluator.evaluate(
                row, run_out["best"]["params"], domain_lz_um=safe_lz, energy_diagnostics=True
            )

        tmp_case = case_json.with_suffix(".json.tmp")
        tmp_case.write_text(
            json.dumps(_native(run_out), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp_case.replace(case_json)

        s_row = _build_summary_row(cid, row, run_out, safe_lz)
        summary_rows.append(s_row)
        _write_summary_files(out_dir, args, summary_rows)

        print(
            f"    Done {cid}: S={s_row['best_joint_score']} (pass={s_row['pass_all']}, hit#{s_row['first_hit_eval']}, evals={s_row['n_evals']}) | "
            f"eW={s_row.get('errW_pct')}%, eD={s_row.get('errD_pct')}%, prof={s_row.get('errProf_pct')}% | "
            f"T_c={s_row.get('T_cell_K')}K, T_s={s_row.get('T_surf_K')}K | "
            f"fails={s_row['n_failed']}, >6000K={s_row['n_over_6000K']} | {s_row.get('elapsed_s')}s"
        )

    _write_summary_files(out_dir, args, summary_rows)
    n_pass = sum(1 for r in summary_rows if r.get("pass_all"))
    hits = [r["first_hit_eval"] for r in summary_rows if r.get("first_hit_eval") is not None]
    mean_hit = f"{np.mean(hits):.2f}" if hits else "N/A"
    print(f"\nCOMPLETED {len(summary_rows)} cases: {n_pass}/{len(summary_rows)} passed all 3 thresholds (mean first hit = #{mean_hit}).")
    print(f"Summary CSV: {out_dir / 'calibration_summary.csv'}")


if __name__ == "__main__":
    main()
