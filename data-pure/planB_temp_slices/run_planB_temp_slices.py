from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INPUTS = OUT / "inputs"
DEFAULT_ZIP = OUT / "inputs.zip"
SOLVER_DIR = ROOT / "Solver_runner" / "Solver"
for p in (str(SOLVER_DIR), str(ROOT / "stage34_clean73_full_rerun_patch")):
    if p not in sys.path:
        sys.path.insert(0, p)

GRID_UM = 5.0
DT_US = 1.0
SUBSTEPS = 8
LX_UM, LY_HALF_UM, LZ_UM = 1400.0, 200.0, 400.0
SCAN_UM = 1000.0
R0_UM = 28.9025
T_SOLIDUS_K, T_LIQUIDUS_K = 1878.15, 1928.15
TARGET_FRAC = 0.80
EXPECTED_CASES = ["P100_V2000", "P200_V2600", "P250_V2600", "P350_V2300"]
NPZ_FILE = OUT / "planB_temp_slices.npz"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(p: Path, payload: dict[str, Any]) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(p)


def write_npz_atomic(arrays: dict[str, np.ndarray]) -> None:
    tmp = NPZ_FILE.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(NPZ_FILE)


def extract_inputs(zip_path: Path) -> tuple[Path, Path]:
    INPUTS.mkdir(parents=True, exist_ok=True)
    wanted = {"CODEX_SLICE_SPEC.md", "planB_4cases_inputs.csv"}
    with zipfile.ZipFile(zip_path) as z:
        by_basename = {Path(n).name: n for n in z.namelist() if Path(n).name in wanted}
        if wanted - set(by_basename):
            raise FileNotFoundError(f"ZIP missing {sorted(wanted - set(by_basename))}")
        spec_path, csv_path = INPUTS / "CODEX_SLICE_SPEC.md", INPUTS / "planB_4cases_inputs.csv"
        spec_path.write_bytes(z.read(by_basename["CODEX_SLICE_SPEC.md"]))
        csv_path.write_bytes(z.read(by_basename["planB_4cases_inputs.csv"]))
    return spec_path, csv_path


def parse_inputs(p: Path) -> list[dict[str, Any]]:
    with p.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if [r.get("case_id") for r in rows] != EXPECTED_CASES:
        raise ValueError(f"Expected ordered cases {EXPECTED_CASES}; got {[r.get('case_id') for r in rows]}")
    for row in rows:
        if row.get("model") != "M4v2_residual_e2e_physics_map":
            raise ValueError(f"Unexpected model in row {row.get('case_id')}: {row.get('model')}")
        for k in ("P_W", "V_mm_s", "eta", "chi", "H_um", "kappa_v", "W_pred_um", "D_pred_um"):
            row[k] = float(row[k])
    return rows


def interp_y_section(half_yz: np.ndarray, dy_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Mirror cell-centered half-domain data and resample to the requested 2*Ny-1 grid."""
    ny, nz = half_yz.shape
    y_half = (np.arange(ny, dtype=np.float64) + 0.5) * dy_um
    y_native = np.concatenate((-y_half[::-1], y_half))
    yz_native = np.concatenate((half_yz[::-1, :], half_yz), axis=0)
    y_full = np.arange(-(ny - 1), ny, dtype=np.float64) * dy_um
    yz = np.empty((len(y_full), nz), dtype=np.float32)
    for k in range(nz):
        yz[:, k] = np.interp(y_full, y_native, yz_native[:, k]).astype(np.float32)
    return yz, y_full


def choose_max_depth_x(frame: np.ndarray, solidus_K: float, dz_um: float, x_um: np.ndarray, laser_um: float) -> tuple[int, float]:
    """Find deepest solidus cell in a (x,y_half,z_bottom_to_top) transient snapshot."""
    mask = frame >= solidus_K
    by_x = np.any(mask, axis=(1, 2))
    min_k = np.full(frame.shape[0], frame.shape[2], dtype=np.int32)
    for i in np.flatnonzero(by_x):
        min_k[i] = int(np.flatnonzero(np.any(mask[i], axis=0))[0])
    if not np.any(by_x):
        raise RuntimeError(f"Snapshot contains no cells at/above solidus {solidus_K:g} K")
    deepest = int(np.min(min_k))
    choices = np.flatnonzero(min_k == deepest)
    ix = int(choices[np.argmin(np.abs(x_um[choices] - laser_um))])
    depth_um = (frame.shape[2] - deepest - 0.5) * dz_um
    return ix, float(depth_um)


def main() -> None:
    zip_path = DEFAULT_ZIP.resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    zip_sha = sha256_file(zip_path)
    spec_path, input_path = extract_inputs(zip_path)
    cases = parse_inputs(input_path)

    import warp as wp
    from production_materials import load_production_materials
    from warp_solver import WarpThermalSolver
    from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal

    material, evaporation, profile = load_production_materials()
    if not math.isclose(float(material.T_solidus), T_SOLIDUS_K, abs_tol=1e-9):
        raise ValueError(f"Solidus mismatch: {material.T_solidus}")
    if not math.isclose(float(material.T_liquidus), T_LIQUIDUS_K, abs_tol=1e-9):
        raise ValueError(f"Liquidus mismatch: {material.T_liquidus}")
    if profile.get("evaporation_branch") != "janaf_nasa":
        raise ValueError(f"Wrong active evaporation branch: {profile.get('evaporation_branch')}")
    if float(profile["diagnostic_guard_limit_K"]) != 8000.0:
        raise ValueError("Unexpected production evaporation guard range")
    eval_path = ROOT / "pure-final" / "stage4_warp_interface" / "evaluation_configuration.json"
    numerics = json.loads(eval_path.read_text(encoding="utf-8"))
    for k, expected in (("grid_um", GRID_UM), ("dt_us", DT_US), ("substeps", SUBSTEPS)):
        if not math.isclose(float(numerics[k]), float(expected), abs_tol=1e-12):
            raise ValueError(f"Frozen numerical setting changed for {k}: {numerics[k]}")
    start_x_um = float(numerics["start_x_um"])
    section_distances = tuple(float(x) for x in numerics["section_distances_um"])

    nx, ny, nz = (int(round(v / GRID_UM)) for v in (LX_UM, LY_HALF_UM, LZ_UM))
    dx = dy = dz = GRID_UM
    x_um = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y_um = np.arange(-(ny - 1), ny, dtype=np.float64) * dy
    z_um = (np.arange(nz, dtype=np.float64) + 0.5) * dz  # bottom -> top
    archive_arrays: dict[str, np.ndarray] = {
        "x_um": x_um,
        "y_um": y_um,
        "z_um": z_um,
        "z_top_is_last": np.asarray(1, dtype=np.uint8),
    }
    rows_summary: list[dict[str, Any]] = []
    run_wall_total = 0.0
    run_started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    print("Plan B: four 80%-scan transient temperature slices on cuda:0", flush=True)
    for index, case in enumerate(cases, 1):
        started = time.perf_counter()
        cid = str(case["case_id"])
        h_um = float(case["H_um"])
        if h_um + 160.0 > LZ_UM:
            raise ValueError(f"H={h_um} um does not leave the frozen 160 um bottom buffer")
        shape = (nx, ny, nz)
        config = {
            "predicted_at_this_case": {
                "eta": float(case["eta"]), "chi": float(case["chi"]),
                "H_um": h_um, "kappa_v": float(case["kappa_v"]),
            },
            "fixed_params": {
                "surface_radius_um": R0_UM, "a_x_um": R0_UM,
                "depth_kernel": "taper_power", "kernel_param": 1.5,
            },
        }
        source = FiniteDepthDualChannelSourceFinal(float(case["P_W"]), config, dx*1e-6, dy*1e-6, dz*1e-6, *shape)
        solver = WarpThermalSolver(
            material=material, source=source, nx=nx, ny=ny, nz=nz,
            dx=dx*1e-6, dy=dy*1e-6, dz=dz*1e-6,
            start_x_um=start_x_um, section_distances_um=section_distances,
            device="cuda:0", evaporation=evaporation,
        )
        scan_duration_s = SCAN_UM * 1e-6 / (float(case["V_mm_s"]) * 1e-3)
        n_scan = max(1, int(math.ceil(scan_duration_s / (DT_US*1e-6) - 1e-12)))
        history_stride = max(1, int(round(n_scan * TARGET_FRAC)))
        captured: dict[str, Any] = {}

        def callback(t_s: float, frame: np.ndarray) -> None:
            frac = t_s / scan_duration_s
            if not captured and abs(frac - TARGET_FRAC) <= 0.025:
                captured["frac"] = float(frac)
                captured["time_s"] = float(t_s)
                captured["half_field"] = np.asarray(frame, dtype=np.float32).copy()

        sim_started = time.perf_counter()
        result = solver.run_simulation(
            speed_mm_s=float(case["V_mm_s"]), scan_length_um=SCAN_UM,
            dt_us=DT_US, substeps=SUBSTEPS, cool_us=0.0,
            history_callback=callback, history_stride=history_stride,
            energy_diagnostics=False, temperature_diagnostics=True,
        )
        solver_call_s = time.perf_counter() - sim_started
        if not captured:
            raise RuntimeError(f"No snapshot captured near 80% scan progress for {cid}")
        field = captured["half_field"]
        if field.shape != shape:
            raise ValueError(f"Unexpected solver field shape {field.shape}, expected {shape}")
        x_laser_um = start_x_um + float(case["V_mm_s"]) * 1000.0 * captured["time_s"]
        x_ix, d_snapshot_um = choose_max_depth_x(field, T_SOLIDUS_K, dz, x_um, x_laser_um)
        txz = field[:, 0, :].astype(np.float32, copy=True)
        tyz, y_resampled_um = interp_y_section(field[x_ix, :, :], dy)
        if txz.shape != (nx, nz) or tyz.shape != (2*ny-1, nz):
            raise AssertionError(f"Slice dimensions mismatch: xz={txz.shape}, yz={tyz.shape}")
        if not np.allclose(y_resampled_um, y_um):
            raise AssertionError("Global y coordinate does not match resampled YZ field")

        tmax = float(result["max_cell_T_K"])
        tsmax = float(result["max_surface_T_K"])
        meta = np.asarray([
            dx, dy, dz, x_laser_um, tmax, tsmax,
            float(case["W_pred_um"]), float(case["D_pred_um"]),
        ], dtype=np.float64)
        archive_arrays[f"{cid}__T_xz"] = txz
        archive_arrays[f"{cid}__T_yz"] = tyz
        archive_arrays[f"{cid}__meta"] = meta
        archive_arrays[f"{cid}__x_max_depth_um"] = np.asarray(x_um[x_ix], dtype=np.float64)
        archive_arrays[f"{cid}__x_max_depth_ix"] = np.asarray(x_ix, dtype=np.int32)
        archive_arrays[f"{cid}__scan_fraction"] = np.asarray(captured["frac"], dtype=np.float64)
        archive_arrays[f"{cid}__snapshot_time_s"] = np.asarray(captured["time_s"], dtype=np.float64)
        run_wall = time.perf_counter() - started
        run_wall_total += run_wall
        summary = {
            "case_id": cid, "model": case["model"], "regime": case["regime"],
            "P_W": case["P_W"], "V_mm_s": case["V_mm_s"], "eta": case["eta"],
            "chi": case["chi"], "H_um": case["H_um"], "kappa_v": case["kappa_v"],
            "scan_fraction": captured["frac"], "snapshot_time_s": captured["time_s"],
            "x_laser_um": x_laser_um, "x_max_depth_um": float(x_um[x_ix]),
            "x_max_depth_index": x_ix, "snapshot_cell_solidus_depth_um": d_snapshot_um,
            "T_max_K": tmax, "T_surf_max_K": tsmax,
            "W_pred_um": case["W_pred_um"], "D_pred_um": case["D_pred_um"],
            "T_xz_shape": list(txz.shape), "T_xz_dtype": str(txz.dtype),
            "T_yz_shape": list(tyz.shape), "T_yz_dtype": str(tyz.dtype),
            "solve_time_s": float(result["solve_time_s"]), "solver_call_wall_s": solver_call_s,
            "run_wall_time_s": run_wall,
        }
        rows_summary.append(summary)
        write_npz_atomic(archive_arrays)
        print(f"[{index}/4] {cid}: f={captured['frac']:.4f}, xL={x_laser_um:.1f} um, xD={x_um[x_ix]:.1f} um, Tcell={tmax:.0f} K, Ts={tsmax:.0f} K, solve={result['solve_time_s']:.2f}s", flush=True)
        del solver, source, field, txz, tyz
        wp.synchronize_device("cuda:0")

    metadata = {
        "status": "complete" if len(rows_summary) == 4 else "partial",
        "input_zip": str(zip_path), "input_zip_sha256": zip_sha,
        "input_csv_sha256": sha256_file(INPUTS / "planB_4cases_inputs.csv"),
        "material_profile_id": profile["profile_id"],
        "evaporation_branch": profile["evaporation_branch"],
        "evaporation_card_sha256": profile["evaporation_card_sha256"],
        "thermal_card_sha256": profile["thermal_card_sha256"],
        "warp_version": getattr(wp, "__version__", "unknown"),
        "gpu": "NVIDIA GeForce RTX 3090",
        "grid_shape": [nx, ny, nz], "domain_um": [LX_UM, LY_HALF_UM, LZ_UM],
        "half_y": True, "grid_um": GRID_UM, "dt_us": DT_US, "substeps": SUBSTEPS,
        "T_solidus_K": T_SOLIDUS_K, "T_liquidus_K": T_LIQUIDUS_K,
        "r0_um": R0_UM, "radius_convention": "measured 1/e^2 intensity radius",
        "depth_kernel": "taper_power", "taper_power": 1.5,
        "snapshot_definition": "Transient 3D field sampled at callback near 80% of the 1000 um laser scan; no post-scan cooling; not independently demonstrated steady-state.",
        "T_xz_definition": "x_scan by z cell-center field at y=0 reconstructed from the symmetry plane; solver native first half-cell center is y=+dy/2 and symmetry implies the same midplane value.",
        "T_yz_definition": "At x index with maximum depth of the solidus-threshold cell mask in the 80% snapshot. Mirror cell-centered half-y field and linearly resample onto uniform y=-195..195 um (2*Ny-1 rows). Native mirrored centers are +/-2.5,...,+/-197.5 um.",
        "z_orientation": "z_um increases bottom-to-top; last array column is top surface",
        "meta_order": ["dx_um", "dy_um", "dz_um", "x_laser_um", "T_max_K", "T_surf_max_K", "W_pred_um", "D_pred_um"],
        "meta_W_D_source": "supplied planB_4cases_inputs.csv M4-v2 predictions",
        "started_utc": run_started_utc, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_count": len(rows_summary), "sum_per_run_wall_time_s": run_wall_total,
        "cases": rows_summary,
        "original_warp_solver_modified": False,
    }
    metadata["npz_sha256"] = sha256_file(NPZ_FILE) if NPZ_FILE.exists() else None
    atomic_json(OUT / "planB_temp_slices_metadata.json", metadata)
    with (OUT / "planB_temp_slices_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        if rows_summary:
            writer = csv.DictWriter(f, fieldnames=list(rows_summary[0].keys()))
            writer.writeheader()
            writer.writerows(rows_summary)
    if len(rows_summary) != 4:
        raise RuntimeError(f"Only completed {len(rows_summary)}/4 cases")
    print(json.dumps({"output": str(NPZ_FILE), "cases": len(rows_summary), "sum_per_run_wall_time_s": run_wall_total}, indent=2), flush=True)


if __name__ == "__main__":
    main()
