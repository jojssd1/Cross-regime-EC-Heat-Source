from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INPUT_DIR = OUT / "inputs"
DEFAULT_ZIP = OUT / "inputs.zip"
PATCH = ROOT / "stage34_clean73_full_rerun_patch"
SOLVER_DIR = ROOT / "Solver_runner" / "Solver"
SYS_PATHS = [str(PATCH), str(SOLVER_DIR)]
for path in SYS_PATHS:
    if path not in sys.path:
        sys.path.insert(0, path)

from contour_metrics_final import shape_error, transverse_section_metrics
from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal
from three_track_metrics import choose_safe_lz_um

T_SOLIDUS_K = 1878.15
T_LIQUIDUS_K = 1928.15
R_SURFACE_UM = 28.9025
GRID_UM = 5.0
DT_US = 1.0
SUBSTEPS = 8
LZ_UM = 400.0
DOMAIN_XY_UM = (1400.0, 200.0)
SCAN_LENGTH_UM = 1000.0
R0_ZIP_SHA256 = "874523adc03f55fbe1dc6784170e82d22f89c9d51d863a15c51c3cf72c0d0f15"
TASK_A_FILE = "holdout14_3d_length_GR_m2_vs_m4v2.csv"
TASK_B_FILE = "holdout14_m4v2_fvm_jacobian_uq.csv"
TASK_B_SUMMARY = "holdout14_m4v2_fvm_jacobian_uq_summary.csv"

TASK_A_FIELDS = [
    "model", "case_id", "P_W", "V_mm_s", "regime",
    "eta", "chi", "H_um", "kappa_v", "W_exp_um", "D_exp_um",
    "W_pred_um", "D_pred_um", "errProf_pct",
    "L_liq_um", "L_sol_um", "W_liq_3d_um", "D_liq_3d_um", "L_over_W",
    "G_median_K_m", "G_p10_K_m", "G_p90_K_m", "R_median_m_s",
    "Tdot_median_K_s", "Tdot_p10_K_s", "Tdot_p90_K_s",
    "scan_frac_a", "scan_frac_b", "quasi_steady_delta_L_pct", "quasi_steady_delta_G_pct",
    "T_max_K", "T_surf_max_K", "status", "solve_time_s", "wall_time_s", "error",
]
TASK_B_FIELDS = [
    "case_id", "P_W", "V_mm_s", "regime", "perturbed_param", "delta_value",
    "eta_base", "chi_base", "H_um_base", "kappa_v_base",
    "eta", "chi", "H_um", "kappa_v",
    "gp95_lo", "gp95_hi", "gp95_sigma_approx",
    "W_base_um", "D_base_um", "errProf_base_pct",
    "W_pert_um", "D_pert_um", "errProf_pert_pct", "dW_dtheta", "dD_dtheta",
    "W_sigma_contribution_um", "D_sigma_contribution_um",
    "uq95_W_halfwidth_indep_um", "uq95_D_halfwidth_indep_um",
    "status", "solve_time_s", "wall_time_s", "error",
]


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def atomic_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def number(v: Any, default: float = math.nan) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def read_zip_inputs(zip_path: Path) -> dict[str, Path]:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    wanted = {
        "holdout14_m2_m4v2_inputs.csv",
        "holdout14_m4v2_gp_95ci.csv",
        "postprocess_3d_fields_template.py",
        "CODEX_TASK_SPEC.md",
    }
    outputs: dict[str, Path] = {}
    with zipfile.ZipFile(zip_path) as archive:
        names = {Path(n).name: n for n in archive.namelist() if Path(n).name in wanted}
        missing = wanted - set(names)
        if missing:
            raise FileNotFoundError(f"ZIP missing required files: {sorted(missing)}")
        for name, internal in names.items():
            out = INPUT_DIR / name
            out.write_bytes(archive.read(internal))
            outputs[name] = out
    return outputs


class Evaluator:
    def __init__(self) -> None:
        import warp as wp
        from production_materials import load_production_materials
        from warp_solver import WarpThermalSolver

        self.wp = wp
        self.Solver = WarpThermalSolver
        self.material, self.evaporation, self.profile = load_production_materials()
        if not math.isclose(float(self.material.T_solidus), T_SOLIDUS_K, abs_tol=1e-9):
            raise ValueError(f"Frozen solidus mismatch: {self.material.T_solidus}")
        if not math.isclose(float(self.material.T_liquidus), T_LIQUIDUS_K, abs_tol=1e-9):
            raise ValueError(f"Frozen liquidus mismatch: {self.material.T_liquidus}")
        if self.profile["evaporation_branch"] != "janaf_nasa":
            raise ValueError("Production evaporation branch is not janaf_nasa")
        cfg_path = ROOT / "pure-final" / "stage4_warp_interface" / "evaluation_configuration.json"
        self.numerics = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key, actual, expected in (("grid_um", self.numerics["grid_um"], GRID_UM),
                                      ("dt_us", self.numerics["dt_us"], DT_US),
                                      ("substeps", self.numerics["substeps"], SUBSTEPS)):
            if not math.isclose(float(actual), float(expected), abs_tol=1e-12):
                raise ValueError(f"Frozen numerical setting mismatch {key}: {actual} != {expected}")
        self.start_x_um = float(self.numerics["start_x_um"])
        self.sections = tuple(float(x) for x in self.numerics["section_distances_um"])
        if R_SURFACE_UM != 28.9025:
            raise AssertionError("The accepted surface radius changed")

    def run(self, case: dict[str, Any], params: dict[str, float], *, capture_3d: bool) -> dict[str, Any]:
        started = time.perf_counter()
        source = solver = None
        frames: dict[str, tuple[float, np.ndarray]] = {}
        try:
            h_um = float(params["H_um"])
            lz_um = choose_safe_lz_um(h_um, base_lz_um=LZ_UM, min_buffer_um=160.0)
            if not math.isclose(lz_um, LZ_UM, abs_tol=1e-12):
                raise ValueError(f"Case H={h_um:g} um requires Lz={lz_um:g} um; this batch is fixed at 400 um")
            domain = [*DOMAIN_XY_UM, LZ_UM]
            shape = [int(round(d / GRID_UM)) for d in domain]
            dx = GRID_UM * 1e-6
            config = {
                "predicted_at_this_case": {
                    "eta": float(params["eta"]), "chi": float(params["chi"]),
                    "H_um": h_um, "kappa_v": float(params["kappa_v"]),
                },
                "fixed_params": {
                    "surface_radius_um": R_SURFACE_UM, "a_x_um": R_SURFACE_UM,
                    "depth_kernel": "taper_power", "kernel_param": 1.5,
                },
            }
            source = FiniteDepthDualChannelSourceFinal(
                float(case["P_W"]), config, dx, dx, dx, *shape
            )
            solver = self.Solver(
                material=self.material, source=source, nx=shape[0], ny=shape[1], nz=shape[2],
                dx=dx, dy=dx, dz=dx, start_x_um=self.start_x_um,
                section_distances_um=self.sections, device="cuda:0", evaporation=self.evaporation,
            )
            scan_duration_s = SCAN_LENGTH_UM * 1e-6 / (float(case["V_mm_s"]) * 1e-3)
            n_scan_steps = max(1, int(math.ceil(scan_duration_s / (DT_US * 1e-6) - 1e-12)))
            history_stride = max(1, n_scan_steps // 10)

            def keep_frame(t_s: float, frame: np.ndarray) -> None:
                if not capture_3d or scan_duration_s <= 0:
                    return
                frac = t_s / scan_duration_s
                if "a" not in frames and 0.35 <= frac <= 0.50:
                    frames["a"] = (frac, np.array(frame, copy=True))
                elif "b" not in frames and 0.55 <= frac <= 0.75:
                    frames["b"] = (frac, np.array(frame, copy=True))

            t0 = time.perf_counter()
            result = solver.run_simulation(
                speed_mm_s=float(case["V_mm_s"]), scan_length_um=SCAN_LENGTH_UM,
                dt_us=DT_US, substeps=SUBSTEPS, cool_us=0.0,
                history_callback=keep_frame if capture_3d else None,
                history_stride=history_stride if capture_3d else 1,
                energy_diagnostics=False, temperature_diagnostics=True,
            )
            solve_time_s = float(result["solve_time_s"])
            call_time_s = time.perf_counter() - t0

            sections: list[tuple[float, dict[str, Any]]] = []
            for j, distance in enumerate(solver.section_distances):
                env = transverse_section_metrics(
                    solver.ny, solver.nz, solver.dy, solver.dz, source.ly, source.lz,
                    result["section_peaks"][j], self.material.T_solidus,
                    surface_temperature=result["section_face_peaks"][j], y_symmetry=True,
                )
                sections.append((float(distance), env))
            best_section, best = max(sections, key=lambda item: item[1]["D_um"])
            w_pred = float(best["W_surface_um"])
            d_pred = float(best["D_um"])
            if not (math.isfinite(w_pred) and math.isfinite(d_pred) and w_pred > 0 and d_pred > 0):
                raise RuntimeError(f"No solidus melt envelope W={w_pred}, D={d_pred}")
            profile_err = float(shape_error(best["profile_depth_um"], best["profile_width_um"], case, d_sim_um=d_pred))
            payload: dict[str, Any] = {
                "status": "complete", "case_id": str(case["case_id"]),
                "P_W": float(case["P_W"]), "V_mm_s": float(case["V_mm_s"]),
                "W_pred_um": w_pred, "D_pred_um": d_pred, "errProf_pct": profile_err,
                "T_max_K": float(result["max_cell_T_K"]),
                "T_surf_max_K": float(result["max_surface_T_K"]),
                "best_section_um": best_section, "solve_time_s": solve_time_s,
                "wall_time_s": time.perf_counter() - started,
                "solver_call_s": call_time_s, "grid_shape": shape, "domain_lz_um": lz_um,
            }
            if capture_3d:
                if set(frames) != {"a", "b"}:
                    raise RuntimeError(f"Expected two mid-scan 3D snapshots; got {sorted(frames)}")
                outputs = []
                for label in ("a", "b"):
                    frac, half_field = frames[label]
                    # The solver stores x_scan, y_half, z (k=0 bottom, k=nz-1 top).
                    # Mirror y to a full symmetric field before using the provided 3D extractor;
                    # this corrects its half-domain width convention and centers dy gradients.
                    full_field = np.concatenate((half_field[:, ::-1, :], half_field), axis=1)
                    metrics = extract_3d_meltpool_metrics(
                        full_field, dx_um=GRID_UM, dy_um=GRID_UM, dz_um=GRID_UM,
                        V_mm_s=float(case["V_mm_s"]), scan_axis=0, depth_axis=2,
                        T_liq=self.material.T_liquidus, T_sol=self.material.T_solidus,
                    )
                    outputs.append((frac, metrics))
                a, b = outputs
                metric_keys = [
                    "L_liq_um", "L_sol_um", "W_3d_um", "D_3d_um",
                    "G_median_K_m", "G_p10_K_m", "G_p90_K_m", "R_median_m_s",
                    "Tdot_median_K_s", "Tdot_p10_K_s", "Tdot_p90_K_s",
                ]
                averaged: dict[str, float] = {}
                for key in metric_keys:
                    av, bv = number(a[1].get(key)), number(b[1].get(key))
                    if not (math.isfinite(av) and math.isfinite(bv)):
                        raise RuntimeError(f"3D extractor returned missing {key}: {a[1]} / {b[1]}")
                    averaged[key] = 0.5 * (av + bv)
                averaged["L_over_W"] = averaged["L_liq_um"] / max(averaged["W_3d_um"], 1e-12)
                averaged["quasi_steady_delta_L_pct"] = abs(number(a[1].get("L_liq_um")) - number(b[1].get("L_liq_um"))) / max(averaged["L_liq_um"], 1e-12) * 100.0
                averaged["quasi_steady_delta_G_pct"] = abs(number(a[1].get("G_median_K_m")) - number(b[1].get("G_median_K_m"))) / max(averaged["G_median_K_m"], 1e-12) * 100.0
                payload.update(averaged)
                payload["scan_frac_a"] = a[0]
                payload["scan_frac_b"] = b[0]
            return payload
        except Exception as exc:
            return {
                "status": "failed", "case_id": str(case.get("case_id", "")),
                "P_W": number(case.get("P_W")), "V_mm_s": number(case.get("V_mm_s")),
                "error": f"{type(exc).__name__}: {exc}",
                "solve_time_s": "", "wall_time_s": time.perf_counter() - started,
            }
        finally:
            if solver is not None:
                del solver
            if source is not None:
                del source
            self.wp.synchronize_device("cuda:0")


def make_targets(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_csv_rows(path)
    return {str(r["case_id"]): {
        "case_id": str(r["case_id"]), "P_W": float(r["P_W"]), "V_mm_s": float(r["V_mm_s"]),
        "W_um": float(r["W_um"]), "D_um": float(r["D_um"]),
        "p": float(r["p"]), "q": float(r["q"]), "regime": str(r["split"]),
    } for r in rows}


def merge_case(input_row: dict[str, Any], targets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    case_id = str(input_row["case_id"])
    if case_id not in targets:
        raise KeyError(f"Input case outside the authorized Holdout-14: {case_id}")
    target = targets[case_id]
    for input_key, target_key in (("P_W", "P_W"), ("V_mm_s", "V_mm_s"),
                                  ("W_target_um", "W_um"), ("D_target_um", "D_um")):
        if abs(float(input_row[input_key]) - float(target[target_key])) > 0.0051:
            raise ValueError(f"Target mismatch {case_id} {input_key}: {input_row[input_key]} vs {target[target_key]}")
    return {**target, "regime": str(input_row["regime"])}


def params_from(row: dict[str, Any]) -> dict[str, float]:
    return {k: float(row[k]) for k in ("eta", "chi", "H_um", "kappa_v")}


def task_a_row(source: dict[str, Any], target: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    row = {k: source[k] for k in ("model", "case_id", "eta", "chi", "H_um", "kappa_v")}
    row.update({
        "P_W": source["P_W"], "V_mm_s": source["V_mm_s"], "regime": source["regime"],
        "W_exp_um": target["W_um"], "D_exp_um": target["D_um"],
    })
    row.update({k: result.get(k, "") for k in (
        "W_pred_um", "D_pred_um", "errProf_pct", "L_liq_um", "L_sol_um", "W_3d_um", "D_3d_um",
        "L_over_W", "G_median_K_m", "G_p10_K_m", "G_p90_K_m", "R_median_m_s",
        "Tdot_median_K_s", "Tdot_p10_K_s", "Tdot_p90_K_s", "scan_frac_a", "scan_frac_b",
        "quasi_steady_delta_L_pct", "quasi_steady_delta_G_pct", "T_max_K", "T_surf_max_K",
        "status", "solve_time_s", "wall_time_s",
    )})
    row["W_liq_3d_um"] = row.pop("W_3d_um")
    row["D_liq_3d_um"] = row.pop("D_3d_um")
    row["error"] = result.get("error", "")
    return row


def relative_ci_row(ci: dict[str, Any], param: str, hat_col: str, lo_col: str, hi_col: str) -> tuple[float, float, float]:
    base = float(ci[hat_col])
    lo, hi = float(ci[lo_col]), float(ci[hi_col])
    if lo > hi:
        raise ValueError(f"Bad GP interval {ci['case_id']} {param}: {lo}>{hi}")
    if not lo - 1e-12 <= base <= hi + 1e-12:
        raise ValueError(f"GP center outside interval {ci['case_id']} {param}")
    sigma = (hi - lo) / (2.0 * 1.96)
    return lo, hi, sigma


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--resume", action="store_true", help="reuse completed rows already checkpointed in output CSVs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = read_zip_inputs(args.zip.resolve())
    sys.path.insert(0, str(INPUT_DIR))
    global build_m4v2_perturbation_table, extract_3d_meltpool_metrics
    from postprocess_3d_fields_template import build_m4v2_perturbation_table, extract_3d_meltpool_metrics
    zip_hash = hashlib.sha256(args.zip.read_bytes()).hexdigest()
    if zip_hash != R0_ZIP_SHA256:
        raise ValueError(f"ZIP changed after preflight: {zip_hash}")
    in_rows = read_csv_rows(inputs["holdout14_m2_m4v2_inputs.csv"])
    ci_rows = read_csv_rows(inputs["holdout14_m4v2_gp_95ci.csv"])
    targets = make_targets(ROOT / "data-pure" / "splits" / "holdout_14.csv")
    if len(in_rows) != 28 or len({r["case_id"] for r in in_rows}) != 14:
        raise ValueError(f"Expected 28 input rows / 14 cases; got {len(in_rows)} rows / {len({r['case_id'] for r in in_rows})} cases")
    if len(ci_rows) != 14 or set(r["case_id"] for r in ci_rows) != set(targets):
        raise ValueError("GP intervals must cover exactly the authorized Holdout-14")
    if set(r["case_id"] for r in in_rows) != set(targets):
        raise ValueError("ZIP rows do not match Holdout-14 identity list")
    models = {r["model"] for r in in_rows}
    expected_models = {"M2_ridge_aligned_gp", "M4v2_residual_e2e_physics_map"}
    if models != expected_models or any(sum(x["model"] == m for x in in_rows) != 14 for m in models):
        raise ValueError(f"Unexpected model rows: {models}")
    m4_rows = [r for r in in_rows if r["model"] == "M4v2_residual_e2e_physics_map"]
    m4_input_by_case = {str(r["case_id"]): r for r in m4_rows}
    perturb_df = build_m4v2_perturbation_table(str(inputs["holdout14_m2_m4v2_inputs.csv"]))
    perturb_rows = perturb_df.to_dict(orient="records")
    if len(perturb_rows) != 56:
        raise ValueError(f"Expected 56 M4-v2 perturbations, got {len(perturb_rows)}")

    meta_path = OUT / "run_metadata.json"
    metadata = {
        "task": "Holdout-14 3D length/GR consistency and M4-v2 local FVM Jacobian",
        "input_zip": str(args.zip.resolve()), "input_zip_sha256": zip_hash,
        "authorized_case_count": 14, "task_a_rows_expected": 28, "task_b_rows_expected": 56,
        "solver_source": "Solver_runner/Solver/warp_solver.py (unchanged)",
        "thermal_card": str((SOLVER_DIR / "data" / "production_materials.json").resolve()),
        "evaporation_card": str((SOLVER_DIR / "data" / "tc4_evaporation_extrapolated_8000K.json").resolve()),
        "evaporation_branch": "janaf_nasa", "evaporation_sha256": "251eb226ff4a8a8c0174c6f0d61068c66a6806582ea1ce55193228adffd70e06",
        "grid_um": GRID_UM, "domain_um": [*DOMAIN_XY_UM, LZ_UM], "half_domain_y_mirrored_for_3d_postprocess": True,
        "dt_us": DT_US, "substeps": SUBSTEPS, "solidus_K": T_SOLIDUS_K, "liquidus_K": T_LIQUIDUS_K,
        "surface_radius_um": R_SURFACE_UM, "radius_convention": "measured 1/e^2 intensity radius", "depth_kernel": "taper_power", "taper_power": 1.5,
        "3d_snapshot_definition": "transient full-field snapshots near 40% and 60% scan progress; their mean is a two-snapshot mid-track diagnostic, not a demonstrated steady state; pairwise L and G differences are retained; no added post-scan cooling",
        "W_pred_D_pred_definition": "Stage-34 cross-section temporal peaks at section distances 505, 605, 705 um, maximum-depth section; solidus interpolation; preserves existing prediction convention",
        "jacobian_definition": "one-sided forward finite differences using the supplied +2% eta, +0.02 chi, +3% H, +3% kappa_v perturbations",
        "uq_propagation": "local linear diagonal approximation from marginal GP95 intervals: sigma=(hi-lo)/3.92, assumes parameter independence; no joint covariance supplied, so not a validated joint 95% interval",
        "dataset_scope": "Only the 14 cases in the supplied Holdout-14 zip and their matching target rows from data-pure/splits/holdout_14.csv",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_json(meta_path, metadata)

    task_a_path = OUT / TASK_A_FILE
    task_b_path = OUT / TASK_B_FILE
    task_a_rows: list[dict[str, Any]] = []
    task_b_rows: list[dict[str, Any]] = []
    if args.resume and task_a_path.exists():
        task_a_rows = read_csv_rows(task_a_path)
    if args.resume and task_b_path.exists():
        task_b_rows = read_csv_rows(task_b_path)
        for existing in task_b_rows:
            base_source = m4_input_by_case[str(existing["case_id"])]
            existing["regime"] = str(base_source["regime"])
            for base_key in ("eta", "chi", "H_um", "kappa_v"):
                existing[f"{base_key}_base"] = float(base_source[base_key])
    a_done = {(r.get("model"), r.get("case_id")) for r in task_a_rows if r.get("status") == "complete"}
    b_done = {(r.get("case_id"), r.get("perturbed_param")) for r in task_b_rows if r.get("status") == "complete"}

    print("Initializing exact production Warp/FVM configuration on cuda:0...", flush=True)
    evaluator = Evaluator()
    print(f"GPU batches start: task A={len(in_rows)} (3D captures), task B={len(perturb_rows)} (M4-v2 FD)", flush=True)
    batch_started = time.perf_counter()
    for idx, source_row in enumerate(in_rows, 1):
        key = (source_row["model"], source_row["case_id"])
        if key in a_done:
            print(f"A {idx:02d}/28 resume skip {key[0]} {key[1]}", flush=True)
            continue
        target = merge_case(source_row, targets)
        params = params_from(source_row)
        print(f"A {idx:02d}/28 {key[0]} {key[1]}", flush=True)
        result = evaluator.run(target, params, capture_3d=True)
        task_a_rows = [r for r in task_a_rows if (r.get("model"), r.get("case_id")) != key]
        task_a_rows.append(task_a_row(source_row, target, result))
        atomic_csv(task_a_path, TASK_A_FIELDS, task_a_rows)
        print(f"  {result['status']} W={result.get('W_pred_um','')} D={result.get('D_pred_um','')} Lliq={result.get('L_liq_um','')} wall={number(result.get('wall_time_s'),0):.2f}s {result.get('error','')}", flush=True)

    a_wall_s = sum(number(r.get("wall_time_s"), 0.0) for r in task_a_rows)
    a_by_key = {(r.get("model"), r.get("case_id")): r for r in task_a_rows}
    m4_base = {r["case_id"]: a_by_key.get(("M4v2_residual_e2e_physics_map", r["case_id"]), {}) for r in m4_rows}
    print(f"Task A complete rows={len(task_a_rows)} wall={a_wall_s:.2f}s; starting 56 M4-v2 perturbations", flush=True)
    b_started = time.perf_counter()
    ci_by_case = {r["case_id"]: r for r in ci_rows}
    for idx, perturb in enumerate(perturb_rows, 1):
        case_id = str(perturb["case_id"])
        param = str(perturb["perturbed_param"])
        key = (case_id, param)
        if key in b_done:
            print(f"B {idx:02d}/56 resume skip {case_id} {param}", flush=True)
            continue
        target = {**targets[case_id], "regime": str(m4_input_by_case[case_id]["regime"])}
        gp = ci_by_case[case_id]
        ci_map = {
            "eta": ("eta_hat", "eta_lo95", "eta_hi95"),
            "chi": ("chi_hat", "chi_lo95", "chi_hi95"),
            "H_um": ("H_hat_um", "H_lo95_um", "H_hi95_um"),
            "kappa_v": ("kv_hat", "kv_lo95", "kv_hi95"),
        }
        hat_col, lo_col, hi_col = ci_map[param]
        gp_lo, gp_hi, sigma = relative_ci_row(gp, param, hat_col, lo_col, hi_col)
        base = m4_base[case_id]
        base_w, base_d = number(base.get("W_pred_um")), number(base.get("D_pred_um"))
        base_ep = number(base.get("errProf_pct"))
        if base.get("status") != "complete":
            raise RuntimeError(f"Missing successful M4 baseline for Jacobian {case_id}: {base}")
        params = {k: float(perturb[k]) for k in ("eta", "chi", "H_um", "kappa_v")}
        print(f"B {idx:02d}/56 {case_id} {param} +{float(perturb['delta_value']):.6g}", flush=True)
        result = evaluator.run(target, params, capture_3d=False)
        delta = float(perturb["delta_value"])
        if result["status"] == "complete":
            dw = (float(result["W_pred_um"]) - base_w) / delta
            dd = (float(result["D_pred_um"]) - base_d) / delta
            wcon = abs(dw) * sigma
            dcon = abs(dd) * sigma
        else:
            dw = dd = wcon = dcon = math.nan
        completed_j = [r for r in task_b_rows if r.get("case_id") == case_id and r.get("status") == "complete"]
        sum_w = math.sqrt(sum(float(r["W_sigma_contribution_um"]) ** 2 for r in completed_j) + (wcon if math.isfinite(wcon) else 0.0) ** 2)
        sum_d = math.sqrt(sum(float(r["D_sigma_contribution_um"]) ** 2 for r in completed_j) + (dcon if math.isfinite(dcon) else 0.0) ** 2)
        task_b_rows = [r for r in task_b_rows if (r.get("case_id"), r.get("perturbed_param")) != key]
        task_b_rows.append({
            "case_id": case_id, "P_W": target["P_W"], "V_mm_s": target["V_mm_s"],
            "regime": target["regime"], "perturbed_param": param, "delta_value": delta,
            **{f"{k}_base": float(m4_input_by_case[case_id][k]) for k in ("eta", "chi", "H_um", "kappa_v")},
            **params, "gp95_lo": gp_lo, "gp95_hi": gp_hi, "gp95_sigma_approx": sigma,
            "W_base_um": base_w, "D_base_um": base_d, "errProf_base_pct": base_ep,
            "W_pert_um": result.get("W_pred_um", ""), "D_pert_um": result.get("D_pred_um", ""),
            "errProf_pert_pct": result.get("errProf_pct", ""), "dW_dtheta": dw, "dD_dtheta": dd,
            "W_sigma_contribution_um": wcon, "D_sigma_contribution_um": dcon,
            "uq95_W_halfwidth_indep_um": 1.96 * sum_w,
            "uq95_D_halfwidth_indep_um": 1.96 * sum_d,
            "status": result["status"], "solve_time_s": result.get("solve_time_s", ""),
            "wall_time_s": result.get("wall_time_s", ""), "error": result.get("error", ""),
        })
        atomic_csv(task_b_path, TASK_B_FIELDS, task_b_rows)
        print(f"  {result['status']} W={result.get('W_pred_um','')} D={result.get('D_pred_um','')} errProf={result.get('errProf_pct','')} wall={number(result.get('wall_time_s'),0):.2f}s {result.get('error','')}", flush=True)

    b_wall_s = sum(number(r.get("wall_time_s"), 0.0) for r in task_b_rows)
    atomic_csv(task_b_path, TASK_B_FIELDS, task_b_rows)
    # Recompute the casewise diagonal-approximation UQ summaries from all completed finite differences.
    b_case_rows: list[dict[str, Any]] = []
    for case_id in targets:
        rs = [r for r in task_b_rows if r.get("case_id") == case_id and r.get("status") == "complete"]
        if len(rs) != 4:
            continue
        first = rs[0]
        sigw = math.sqrt(sum(float(r["W_sigma_contribution_um"]) ** 2 for r in rs))
        sigd = math.sqrt(sum(float(r["D_sigma_contribution_um"]) ** 2 for r in rs))
        b_case_rows.append({
            "case_id": case_id, "P_W": first["P_W"], "V_mm_s": first["V_mm_s"], "regime": first["regime"],
            "W_base_um": first["W_base_um"], "D_base_um": first["D_base_um"],
            "uq95_W_halfwidth_indep_um": 1.96 * sigw,
            "uq95_D_halfwidth_indep_um": 1.96 * sigd,
            "uq95_W_indep_lo_um": float(first["W_base_um"]) - 1.96 * sigw,
            "uq95_W_indep_hi_um": float(first["W_base_um"]) + 1.96 * sigw,
            "uq95_D_indep_lo_um": float(first["D_base_um"]) - 1.96 * sigd,
            "uq95_D_indep_hi_um": float(first["D_base_um"]) + 1.96 * sigd,
            "parameter_correlation_assumption": "independent diagonal GP covariance approximation; joint covariance unavailable",
            "status": "complete",
        })
    if b_case_rows:
        uq_by_case = {r["case_id"]: r for r in b_case_rows}
        for row in task_b_rows:
            uq = uq_by_case.get(str(row.get("case_id")))
            if uq is not None:
                row["uq95_W_halfwidth_indep_um"] = uq["uq95_W_halfwidth_indep_um"]
                row["uq95_D_halfwidth_indep_um"] = uq["uq95_D_halfwidth_indep_um"]
        atomic_csv(task_b_path, TASK_B_FIELDS, task_b_rows)
        atomic_csv(OUT / TASK_B_SUMMARY, list(b_case_rows[0].keys()), b_case_rows)

    # Preserve run times and completion state, even if one evaluation was invalid.
    a_success = sum(r.get("status") == "complete" for r in task_a_rows)
    b_success = sum(r.get("status") == "complete" for r in task_b_rows)
    total_s = a_wall_s + b_wall_s
    metadata.update({
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_a_sum_per_run_wall_time_s": a_wall_s, "task_a_success_count": a_success, "task_a_failure_count": len(task_a_rows) - a_success,
        "task_b_sum_per_run_wall_time_s": b_wall_s, "task_b_success_count": b_success, "task_b_failure_count": len(task_b_rows) - b_success,
        "sum_per_run_wall_time_s": total_s, "task_a_csv_rows": len(task_a_rows), "task_b_csv_rows": len(task_b_rows),
        "task_b_uq_summary_csv_rows": len(b_case_rows),
        "uq_warning": "The diagonal propagation is an approximation based solely on marginal GP intervals. It is not a validated joint 95% uncertainty interval without the joint parameter covariance.",
    })
    atomic_json(meta_path, metadata)
    print(json.dumps({k: metadata[k] for k in (
        "task_a_sum_per_run_wall_time_s", "task_a_success_count", "task_a_failure_count",
        "task_b_sum_per_run_wall_time_s", "task_b_success_count", "task_b_failure_count",
        "sum_per_run_wall_time_s", "task_b_uq_summary_csv_rows",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
