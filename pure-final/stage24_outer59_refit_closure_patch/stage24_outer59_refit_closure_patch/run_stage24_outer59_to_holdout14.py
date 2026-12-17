"""Stage 24 Standard Nested-CV Final Refit (Outer Train-59 -> Sealed Holdout-14).

Strict nested cross-validation protocol:
1. Merges `inner_train_47` (Stage 21 archive) + `inner_validation_12` (calibrated via
   identical frozen Stage 21 pipeline) into the complete 59-case Outer Training Set
   (`pure-final/data/splits/train_59_targets.csv`) + all ~660-680 unique Warp trajectories.
2. Enforces strict data-leakage firewall: ZERO Holdout-14 cases may enter training.
3. Fits the 6D Global Forward Physics Surrogate on all Outer-59 trajectories and aligns
   all 59 development cases along the eta-chi evaporation ridge in dimensionless physics
   coordinates (log PiH, log Pe).
4. Trains & freezes the final Outer-59 predictors:
     - M2_ridge_aligned_gp : Pure physical parameter transfer (~0.6 ms/case)
     - M3_fwd6d_zeroshot   : GP-guided 6D forward zero-shot inversion (~95 ms/case, primary)
   (Optionally M0_indep_4gp and M1_coupled_4gp via --models for full table parity.)
5. Evaluates each frozen Outer-59 model with a SINGLE zero-iteration forward Warp GPU
   simulation per case on the sealed 14-case Holdout set (with optional --audit-energy).

Usage (from project root):
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run --no-capture-output -n pytorch-gpu python -B stage24_outer59_refit_closure_patch/run_stage24_outer59_to_holdout14.py --audit-energy
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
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
    contour_points_um,
    shape_error,
    target_area_fill_factor,
    transverse_section_metrics,
)
from cross_case_surrogates_outer59 import (
    CrossCaseSurrogatePredictor,
    DEFAULT_EVAP_COUPLING_C,
    GlobalForwardSurrogate6D,
    load_multi_archive_training_data,
)
from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal
from pilot_optimizer_final import _native


ALL_MODELS = (
    "M0_indep_4gp",
    "M1_coupled_4gp",
    "M2_ridge_aligned_gp",
    "M3_fwd6d_zeroshot",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_project_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).resolve()
    for cand in [Path.cwd(), PATCH_DIR.parent, PATCH_DIR]:
        if (cand / "Solver_runner/Solver/warp_solver.py").exists():
            return cand.resolve()
    raise FileNotFoundError(
        "Cannot locate Solver_runner/Solver/warp_solver.py; pass --project-root explicitly."
    )


def choose_safe_lz_um(h_um: float, base_lz_um: float = 400.0, min_buffer_um: float = 160.0) -> float:
    needed = float(h_um) + float(min_buffer_um)
    if needed <= float(base_lz_um):
        return float(base_lz_um)
    return float(math.ceil(needed / 50.0) * 50.0)


def _read_csv_dict(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _normalize_target_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": str(r.get("case_id", "")).strip(),
        "P_W": float(r.get("P_W", r.get("P"))),
        "V_mm_s": float(r.get("V_mm_s", r.get("V"))),
        "W_um": float(r.get("W_um", r.get("W_exp_um"))),
        "D_um": float(r.get("D_um", r.get("D_exp_um"))),
        "p": float(r["p"]),
        "q": float(r["q"]),
    }


def _has_geometry_cols(rows: list[dict[str, str]]) -> bool:
    if not rows:
        return False
    cols = set(rows[0].keys())
    has_w = ("W_um" in cols) or ("W_exp_um" in cols)
    has_d = ("D_um" in cols) or ("D_exp_um" in cols)
    return ("case_id" in cols) and has_w and has_d and ("p" in cols) and ("q" in cols)


def discover_holdout14(
    root: Path,
    explicit_csv: str | None,
    dev59_ids: set[str],
) -> tuple[list[dict[str, Any]], str]:
    if explicit_csv:
        p = Path(explicit_csv)
        if not p.is_absolute():
            p = (root / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Explicit --holdout-csv not found: {p}")
        raw = _read_csv_dict(p)
        if not _has_geometry_cols(raw):
            raise ValueError(f"{p} is missing required geometry columns")
        norm = [_normalize_target_row(r) for r in raw]
        if len(norm) > 14:
            norm = [r for r in norm if r["case_id"] not in dev59_ids]
        return norm, str(p)

    candidate_paths: list[Path] = []
    manifest_p = root / "pure-final/data/splits/manifest.json"
    if manifest_p.exists():
        try:
            mf = json.loads(manifest_p.read_text(encoding="utf-8"))
            def _walk_strings(obj: Any):
                if isinstance(obj, str) and obj.endswith(".csv"):
                    yield obj
                elif isinstance(obj, dict):
                    for v in obj.values():
                        yield from _walk_strings(v)
                elif isinstance(obj, list):
                    for v in obj:
                        yield from _walk_strings(v)
            for s in _walk_strings(mf):
                low = s.lower()
                if any(tok in low for tok in ("14", "holdout", "test", "73", "master", "all")):
                    for base in (root, manifest_p.parent, root / "pure-final/data", root / "pure-final"):
                        cp = (base / s).resolve()
                        if cp.exists() and cp not in candidate_paths:
                            candidate_paths.append(cp)
        except Exception:
            pass

    scan_dirs = [
        root / "pure-final/data/splits",
        root / "pure-final/data/sealed",
        root / "pure-final/data/holdout",
        root / "pure-final/data",
        root / "data",
        root,
    ]
    for sd in scan_dirs:
        if not sd.exists():
            continue
        for cp in sorted(sd.glob("*.csv")):
            low = cp.name.lower()
            if any(tok in low for tok in ("14", "holdout", "test", "outer_test", "blind", "sealed")):
                if cp.resolve() not in candidate_paths:
                    candidate_paths.append(cp.resolve())

    for cp in candidate_paths:
        try:
            raw = _read_csv_dict(cp)
            if len(raw) == 14 and _has_geometry_cols(raw):
                norm = [_normalize_target_row(r) for r in raw]
                ids = {r["case_id"] for r in norm}
                if len(ids) == 14 and ids.isdisjoint(dev59_ids):
                    return norm, str(cp)
        except Exception:
            continue

    for sd in scan_dirs:
        if not sd.exists():
            continue
        for cp in sorted(sd.rglob("*.csv")):
            low = cp.name.lower()
            if any(skip in low for skip in ("summary", "prediction", "membership")):
                continue
            try:
                raw = _read_csv_dict(cp)
                if len(raw) >= 73 and _has_geometry_cols(raw):
                    norm_all = [_normalize_target_row(r) for r in raw]
                    holdout = [r for r in norm_all if r["case_id"] not in dev59_ids]
                    if len(holdout) == 14:
                        return holdout, f"{cp} (filtered to 14 non-dev59 cases)"
            except Exception:
                continue

    raise FileNotFoundError(
        "Could not auto-discover sealed Holdout-14 CSV; pass --holdout-csv explicitly."
    )


def summarize_subset(rows: list[dict[str, Any]], model_name: str, label: str) -> dict[str, Any]:
    good = [r for r in rows if r["status"] == "complete"]
    n_tot = len(rows)
    n_ok = len(good)
    if n_ok == 0:
        return {"model": model_name, "subset": label, "n_cases": n_tot, "n_complete": 0, "n_failed": n_tot}
    ew = [abs(r["errW_pct"]) for r in good]
    ed = [abs(r["errD_pct"]) for r in good]
    ep = [r["errProf_pct"] for r in good]
    sc = [r["joint_score"] for r in good]
    return {
        "model": model_name,
        "subset": label,
        "n_cases": n_tot,
        "n_complete": n_ok,
        "n_failed": n_tot - n_ok,
        "pass_all_cnt": sum(1 for r in good if r["pass_all"]),
        "pass_all_pct": round(100.0 * sum(1 for r in good if r["pass_all"]) / n_tot, 1),
        "pass_double5_cnt": sum(1 for r in good if r["pass_double5"]),
        "pass_double5_pct": round(100.0 * sum(1 for r in good if r["pass_double5"]) / n_tot, 1),
        "pass_double10_cnt": sum(1 for r in good if r["pass_double10"]),
        "pass_double10_pct": round(100.0 * sum(1 for r in good if r["pass_double10"]) / n_tot, 1),
        "mean_abs_errW_pct": round(float(np.mean(ew)), 2),
        "median_abs_errW_pct": round(float(np.median(ew)), 2),
        "max_abs_errW_pct": round(float(np.max(ew)), 2),
        "mean_abs_errD_pct": round(float(np.mean(ed)), 2),
        "median_abs_errD_pct": round(float(np.median(ed)), 2),
        "max_abs_errD_pct": round(float(np.max(ed)), 2),
        "mean_errProf_pct": round(float(np.mean(ep)), 2),
        "median_errProf_pct": round(float(np.median(ep)), 2),
        "max_errProf_pct": round(float(np.max(ep)), 2),
        "mean_joint_score": round(float(np.mean(sc)), 4),
        "median_joint_score": round(float(np.median(sc)), 4),
        "max_joint_score": round(float(np.max(sc)), 4),
        "n_over_6000K": sum(1 for r in good if r["over_6000K"]),
        "max_T_cell_K": round(float(np.max([r["T_cell_K"] for r in good])), 1),
        "max_T_surf_K": round(float(np.max([r["T_surf_K"] for r in good])), 1),
        "n_inv_gt_200K": sum(1 for r in good if r["inversion_K"] > 200.0),
        "mean_cpu_infer_ms": round(float(np.mean([r["cpu_infer_ms"] for r in good])), 2),
        "total_solve_s": round(float(sum(r["solve_time_s"] for r in good)), 2),
    }


class WarpBlindTestEvaluator:
    def __init__(self, project_root: Path, *, r_surface_um: float = 28.9025, base_lz_um: float = 400.0) -> None:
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
        self.base_lz_um = float(base_lz_um)

    def evaluate_once(self, row: dict[str, Any], params: dict[str, float], *, audit_energy: bool = False) -> dict[str, Any]:
        started = time.perf_counter()
        source, solver = None, None
        lz_um = choose_safe_lz_um(params["H_um"], base_lz_um=self.base_lz_um)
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
                    "depth_kernel": "taper_power",
                    "kernel_param": 1.5,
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
            t0 = time.perf_counter()
            result = solver.run_simulation(
                speed_mm_s=float(row["V_mm_s"]),
                scan_length_um=self.numerics["scan_length_um"],
                dt_us=self.numerics["dt_us"],
                substeps=self.numerics["substeps"],
                energy_diagnostics=bool(audit_energy),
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
                sections.append((distance, env))
            section, best = max(sections, key=lambda x: x[1]["D_um"])
            w, d = float(best["W_surface_um"]), float(best["D_um"])
            if w <= 0.0 or d <= 0.0:
                raise ValueError("No nonzero solidus melt envelope")

            w_tgt = float(row["W_um"])
            d_tgt = float(row["D_um"])
            dw_tgt = d_tgt / w_tgt
            regime = "conduction" if dw_tgt < 0.50 else ("transition" if dw_tgt < 1.00 else "keyhole")

            e_w = 100.0 * (w / w_tgt - 1.0)
            e_d = 100.0 * (d / d_tgt - 1.0)
            contour = shape_error(best["profile_depth_um"], best["profile_width_um"], row, d_sim_um=d)
            t_cell = float(result["max_cell_T_K"])
            t_surf = float(result["max_surface_T_K"])
            joint_s = max(abs(e_w) / 5.0, abs(e_d) / 5.0, contour / 10.0)

            out = {
                "status": "complete",
                "case_id": row["case_id"],
                "P_W": float(row["P_W"]),
                "V_mm_s": float(row["V_mm_s"]),
                "DW_target": dw_tgt,
                "regime": regime,
                "domain_lz_um": lz_um,
                "params": config["predicted_at_this_case"],
                "W_target_um": w_tgt,
                "W_pred_um": w,
                "D_target_um": d_tgt,
                "D_pred_um": d,
                "p_target": float(row["p"]),
                "q_target": float(row["q"]),
                "errW_pct": e_w,
                "errD_pct": e_d,
                "errProf_pct": contour,
                "joint_score": joint_s,
                "pass_double5": abs(e_w) <= 5.0 and abs(e_d) <= 5.0,
                "pass_double10": abs(e_w) <= 10.0 and abs(e_d) <= 10.0,
                "pass_all": abs(e_w) <= 5.0 and abs(e_d) <= 5.0 and contour <= 10.0,
                "fill_sim": area_fill_factor(best),
                "fill_target": target_area_fill_factor(float(row["p"]), float(row["q"])),
                "q_surf_GW_m2": source.surface_peak_flux_GW_m2(),
                "I_vol_GW_s05_m2": source.volume_line_intensity_GW_s05_m2(float(row["V_mm_s"])),
                "T_cell_K": t_cell,
                "T_surf_K": t_surf,
                "inversion_K": t_cell - t_surf,
                "over_6000K": max(t_cell, t_surf) > 6000.0,
                "best_section_um": float(section),
                "solve_time_s": float(result["solve_time_s"]),
                "solver_call_s": solver_call_s,
                "elapsed_s": time.perf_counter() - started,
                "contour_y_depth_um": contour_points_um(best),
            }
            if audit_energy and "energy_diagnostics" in result:
                out["energy_diagnostics"] = result["energy_diagnostics"]
            return out
        except Exception as exc:
            return {
                "status": "failed",
                "case_id": row["case_id"],
                "P_W": float(row["P_W"]),
                "V_mm_s": float(row["V_mm_s"]),
                "params": dict(params),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_s": time.perf_counter() - started,
            }
        finally:
            del source, solver
            gc.collect()
            self.wp.synchronize_device("cuda:0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 24 Outer-59 refit & Holdout-14 final evaluation.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument(
        "--train47-dir",
        type=str,
        default="pure-final/stage21_composite_parego8_train47",
    )
    parser.add_argument(
        "--val12-dir",
        type=str,
        default="pure-final/stage24_composite_parego8_val12",
    )
    parser.add_argument("--holdout-csv", type=str, default=None)
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["M2_ridge_aligned_gp", "M3_fwd6d_zeroshot"],
        choices=ALL_MODELS,
    )
    parser.add_argument("--coord-mode", type=str, choices=("dimless", "logpv"), default="dimless")
    parser.add_argument("--evap-c", type=float, default=DEFAULT_EVAP_COUPLING_C)
    parser.add_argument("--audit-energy", action="store_true")
    parser.add_argument("--out-dir", type=str, default="pure-final/stage24_outer59_holdout14")
    parser.add_argument("--r-surface-um", type=float, default=28.9025)
    parser.add_argument("--domain-lz-um", type=float, default=400.0)
    args = parser.parse_args()

    root = find_project_root(args.project_root)

    # 1. Load complete 59-case outer training target table (strictly disjoint from Holdout-14)
    dev59_raw = _read_csv_dict(root / "pure-final/data/splits/train_59_targets.csv")
    dev59_norm = [_normalize_target_row(r) for r in dev59_raw]
    assert len(dev59_norm) == 59, f"Expected 59 outer train cases, got {len(dev59_norm)}"
    dev59_by_id = {r["case_id"]: r for r in dev59_norm}
    dev59_ids = set(dev59_by_id.keys())

    # 2. Discover & strictly verify Holdout-14
    holdout_rows, holdout_source = discover_holdout14(root, args.holdout_csv, dev59_ids)
    holdout_ids = {r["case_id"] for r in holdout_rows}
    assert len(holdout_rows) == 14 and len(holdout_ids) == 14
    assert holdout_ids.isdisjoint(dev59_ids), "Holdout-14 overlaps with Outer Train-59!"

    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "frozen_models_outer59"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 3. Merge Stage 21 (47) + Val-12 (12) calibration archives -> Outer Train-59
    t0 = time.perf_counter()
    optima59, traj59 = load_multi_archive_training_data(
        [root / args.train47_dir, root / args.val12_dir],
        dev59_ids,
        dev59_by_id,
    )
    print(
        f"Loaded Outer Train-59 archive in {time.perf_counter() - t0:.2f} s: "
        f"{len(optima59)} calibrated optima, {len(traj59)} unique Warp trajectories (0 holdout overlap)."
    )

    # 4. Fit 6D Global Forward Physics Surrogate on ALL ~670 Outer-59 trajectories
    fwd6d = None
    if any(m in ("M2_ridge_aligned_gp", "M3_fwd6d_zeroshot") for m in args.models):
        t_fwd = time.perf_counter()
        fwd6d = GlobalForwardSurrogate6D().fit(traj59)
        print(f"Fitted GlobalForwardSurrogate6D on {fwd6d.n_samples} Outer-59 Warp runs in {time.perf_counter() - t_fwd:.2f} s.")
        for k, diag in fwd6d.fit_diagnostics.items():
            print(f"  6D GP [{k:4s}] train R^2 = {diag['train_R2']:.5f}")

    # 5. Fit & freeze Outer-59 predictors
    predictors: dict[str, CrossCaseSurrogatePredictor] = {}
    pkl_hashes: dict[str, str] = {}
    shared_aligned_59 = None

    for m_name in args.models:
        t_m = time.perf_counter()
        pred = CrossCaseSurrogatePredictor(
            m_name,
            evap_coupling_c=args.evap_c,
            r_surface_um=args.r_surface_um,
            coord_mode=args.coord_mode,
        ).fit(optima59, fwd6d=fwd6d, prealigned_rows=shared_aligned_59)
        if pred.aligned_train_rows is not None and shared_aligned_59 is None:
            shared_aligned_59 = pred.aligned_train_rows
            aln_csv = out_dir / "ridge_aligned_outer59.csv"
            with aln_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(shared_aligned_59[0].keys()))
                w.writeheader()
                w.writerows(shared_aligned_59)
        pkl_p = models_dir / f"{m_name}_outer59.pkl"
        pred.save(pkl_p)
        pkl_hashes[m_name] = sha256_file(pkl_p)
        predictors[m_name] = pred
        print(f"Fitted & froze {m_name} ({args.coord_mode}) in {time.perf_counter() - t_m:.2f} s | SHA256={pkl_hashes[m_name][:12]}...")

    # 6. Single-shot forward Warp evaluation on sealed Holdout-14
    evaluator = WarpBlindTestEvaluator(root, r_surface_um=args.r_surface_um, base_lz_um=args.domain_lz_um)
    all_flat: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    detailed_by_model: dict[str, list[dict[str, Any]]] = {}

    for m_name in args.models:
        predictor = predictors[m_name]
        print(f"\n================ Evaluating Outer-59 {m_name} on Holdout-14 ================")
        m_results = []
        for idx, hrow in enumerate(holdout_rows, 1):
            cid = hrow["case_id"]
            p_w, v_mms = float(hrow["P_W"]), float(hrow["V_mm_s"])
            tp = time.perf_counter()
            params_hat = predictor.predict_params(p_w, v_mms)
            infer_ms = (time.perf_counter() - tp) * 1000.0
            res = evaluator.evaluate_once(hrow, params_hat, audit_energy=args.audit_energy)
            res["model"] = m_name
            res["cpu_infer_ms"] = round(infer_ms, 2)
            m_results.append(res)

            flat = {
                "model": m_name,
                "case_id": cid,
                "P_W": p_w,
                "V_mm_s": v_mms,
                "status": res["status"],
                "DW_target": round(res.get("DW_target", hrow["D_um"] / hrow["W_um"]), 4),
                "regime": res.get("regime", ""),
                "cpu_infer_ms": res["cpu_infer_ms"],
                "eta": round(params_hat["eta"], 4),
                "chi": round(params_hat["chi"], 4),
                "H_um": round(params_hat["H_um"], 2),
                "kappa_v": round(params_hat["kappa_v"], 3),
            }
            if res["status"] == "complete":
                flat.update(
                    {
                        "W_target_um": round(res["W_target_um"], 2),
                        "W_pred_um": round(res["W_pred_um"], 2),
                        "D_target_um": round(res["D_target_um"], 2),
                        "D_pred_um": round(res["D_pred_um"], 2),
                        "errW_pct": round(res["errW_pct"], 2),
                        "errD_pct": round(res["errD_pct"], 2),
                        "errProf_pct": round(res["errProf_pct"], 2),
                        "joint_score": round(res["joint_score"], 4),
                        "pass_all": res["pass_all"],
                        "pass_double5": res["pass_double5"],
                        "pass_double10": res["pass_double10"],
                        "fill_sim": round(res["fill_sim"], 3),
                        "fill_target": round(res["fill_target"], 3),
                        "q_surf_GW_m2": round(res["q_surf_GW_m2"], 2),
                        "I_vol_GW_s05_m2": round(res["I_vol_GW_s05_m2"], 4),
                        "T_cell_K": round(res["T_cell_K"], 1),
                        "T_surf_K": round(res["T_surf_K"], 1),
                        "inversion_K": round(res["inversion_K"], 1),
                        "over_6000K": res["over_6000K"],
                        "solve_time_s": round(res["solve_time_s"], 3),
                    }
                )
                print(
                    f"  [{idx:02d}/14] {cid:10s} ({flat['regime'][:4]:4s}) | "
                    f"eW={flat['errW_pct']:+6.2f}%, eD={flat['errD_pct']:+6.2f}%, prof={flat['errProf_pct']:5.2f}% "
                    f"(S={flat['joint_score']:.3f}) | Tc={flat['T_cell_K']:.0f}K Ts={flat['T_surf_K']:.0f}K"
                )
            else:
                print(f"  [{idx:02d}/14] {cid:10s} | FAILED: {res.get('error')}")
            all_flat.append(flat)

        detailed_by_model[m_name] = m_results
        all_metrics.append(summarize_subset(m_results, m_name, "ALL_HOLDOUT_14"))
        for reg in ("conduction", "transition", "keyhole"):
            sub = [r for r in m_results if r.get("regime") == reg]
            if sub:
                all_metrics.append(summarize_subset(sub, m_name, f"regime_{reg}"))

    # Save CSVs & JSON
    with (out_dir / "outer59_holdout14_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_flat[0].keys()))
        w.writeheader()
        w.writerows(all_flat)

    with (out_dir / "outer59_holdout14_metrics_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_metrics[0].keys()))
        w.writeheader()
        w.writerows(all_metrics)

    (out_dir / "stage24_outer59_summary.json").write_text(
        json.dumps(
            _native(
                {
                    "protocol": "stage24_nested_cv_outer59_refit_to_holdout14",
                    "args": vars(args),
                    "n_outer59_optima": len(optima59),
                    "n_outer59_trajectories": len(traj59),
                    "holdout_source": holdout_source,
                    "frozen_model_sha256": pkl_hashes,
                    "fwd6d_fit_diagnostics": fwd6d.fit_diagnostics if fwd6d is not None else None,
                    "metrics_summary": all_metrics,
                    "detailed_holdout14": detailed_by_model,
                }
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n================ STAGE 24 OUTER-59 -> HOLDOUT-14 SUMMARY ================")
    for r in all_metrics:
        if r["subset"] == "ALL_HOLDOUT_14":
            print(
                f"  {r['model']:20s} | PassAll={r['pass_all_cnt']:2d}/14, Dbl5={r['pass_double5_cnt']:2d}/14, Dbl10={r['pass_double10_cnt']:2d}/14 | "
                f"|eW|={r['mean_abs_errW_pct']:4.2f}%, |eD|={r['mean_abs_errD_pct']:4.2f}%, prof={r['mean_errProf_pct']:5.2f}% (med {r['median_errProf_pct']:4.2f}%), "
                f"S={r['mean_joint_score']:.3f} | >6000K={r['n_over_6000K']}, inv>200K={r['n_inv_gt_200K']}"
            )
    print(f"Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
