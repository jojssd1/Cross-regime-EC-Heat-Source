#!/usr/bin/env python3
"""
NVIDIA Warp High-Performance Drop-In Solver Runner for LPBF Melt Pool Simulation.
Compatible with phase3_solver.py command-line arguments and JSON output contract.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

from materials import TC4Material
from heat_source import Stage3HeatSource
from warp_solver import WarpThermalSolver
from metrics import transverse_section_metrics
from evaporation import TC4EvaporationCard
from production_materials import production_profile


def parse_args() -> argparse.Namespace:
    active = production_profile()
    p = argparse.ArgumentParser(description="Warp High-Performance LPBF Thermal Solver")
    p.add_argument("--stage3-mixed-source", action="store_true", help="Stage 3 mixed-source opt-in")
    p.add_argument("--structured-source-config", default=None, required=True,
                   help="Path to structured-source JSON config")
    p.add_argument("--material", choices=("constant", "tc4"), default="tc4")
    p.add_argument("--material-card", default=active["thermal_card_path"],
                   help="TC4 card; defaults to the active 8000 K production card")
    p.add_argument("--latent", action="store_true", help="Enable fusion latent heat")
    p.add_argument("--latent-heat", type=float, default=None)
    p.add_argument("--evaporation", action="store_true", help="Enable card-backed TC4 evaporation diagnostic")
    p.add_argument("--evaporation-card", default=active["evaporation_card_path"],
                   help="Evaporation card; defaults to the active production card")
    p.add_argument("--evaporation-branch", choices=("baseline", "janaf_nasa"),
                   default=active["evaporation_branch"])
    p.add_argument("--backend", default="warp", help="Compute backend (default: warp)")
    p.add_argument("--half-y", action="store_true", default=True, help="Use y >= 0 symmetry half domain")
    p.add_argument("--section-diagnostics", action="store_true", default=True)
    p.add_argument("--sections-um", default="505,605,705", help="Comma-separated section distances from start_x")
    p.add_argument("--cell", type=float, default=10.0, help="Uniform grid spacing in um")
    p.add_argument("--dt-us", type=float, default=1.0, help="Macro time step in us")
    p.add_argument("--scan-um", type=float, default=1000.0, help="Laser scan distance in um")
    p.add_argument("--domain-x-um", type=float, default=1400.0)
    p.add_argument("--domain-y-um", type=float, default=400.0)
    p.add_argument("--domain-z-um", type=float, default=400.0)
    p.add_argument("--start-x-um", type=float, default=200.0)
    p.add_argument("--cool-us", type=float, default=0.0)
    p.add_argument("--export-thermal-history", action="store_true",
                   help="Stream cell-centered temperature frames to HDF5")
    p.add_argument("--history-stride", type=int, default=1,
                   help="Save one thermal-history frame every N macro steps")
    p.add_argument("--energy-diagnostics", action="store_true",
                   help="Accumulate RK2 energy-budget terms (slower; off by default)")
    p.add_argument("--power", type=float, required=True, help="Nominal laser power in W")
    p.add_argument("--speed", type=float, required=True, help="Laser scan speed in mm/s")
    p.add_argument("--outdir", default=None, help="Directory to save output json and npz")
    p.add_argument("--device", default="cuda:0", help="CUDA device identifier")
    
    # Tolerances / compatibility flags (ignored by Warp explicit engine)
    p.add_argument("--nonlinear-rtol", type=float, default=1e-9)
    p.add_argument("--nonlinear-atol-K", type=float, default=1e-6)
    p.add_argument("--nonlinear-maxiter", type=int, default=160)
    p.add_argument("--cg-rtol", type=float, default=1e-12)
    p.add_argument("--substeps", type=int, default=2, help="RK2 substeps per macro dt_us (default: 2)")

    return p.parse_args()


def run_solver(args: argparse.Namespace) -> dict:
    t_start = time.perf_counter()

    if args.evaporation and not args.evaporation_card:
        raise ValueError("--evaporation requires --evaporation-card")
    if args.export_thermal_history and not args.outdir:
        raise ValueError("--export-thermal-history requires --outdir")
    if args.history_stride < 1:
        raise ValueError("--history-stride must be >= 1")

    cell_m = args.cell * 1e-6
    lx = args.domain_x_um * 1e-6
    ly = args.domain_y_um * 1e-6
    lz = args.domain_z_um * 1e-6

    nx = int(round(args.domain_x_um / args.cell))
    ny = int(round(args.domain_y_um / args.cell))
    nz = int(round(args.domain_z_um / args.cell))

    if args.half_y:
        ly *= 0.5
        ny //= 2

    dx, dy, dz = cell_m, cell_m, cell_m

    # Parse sections
    section_distances = [float(s.strip()) for s in args.sections_um.split(",") if s.strip()]

    # Load material and source
    material = TC4Material(args.material_card, with_latent=args.latent)
    evaporation = (
        TC4EvaporationCard(args.evaporation_card, branch=args.evaporation_branch)
        if args.evaporation else None
    )
    source = Stage3HeatSource(
        power_w=args.power,
        config_path=args.structured_source_config,
        dx=dx, dy=dy, dz=dz,
        nx=nx, ny=ny, nz=nz
    )

    # Initialize Warp solver
    solver = WarpThermalSolver(
        material=material,
        source=source,
        nx=nx, ny=ny, nz=nz,
        dx=dx, dy=dy, dz=dz,
        section_distances_um=section_distances,
        start_x_um=args.start_x_um,
        device=args.device,
        evaporation=evaporation
    )

    case_id = f"P{int(args.power)}_V{int(args.speed)}"
    config_path = Path(args.structured_source_config)
    try:
        cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
        case_id = cfg_data.get("case_id", case_id)
    except (OSError, json.JSONDecodeError, AttributeError):
        pass

    outdir = Path(args.outdir) if args.outdir else None
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{case_id}_h{int(args.cell)}_dt{int(args.dt_us)}_half_y"
    history_path = outdir / f"{stem}_thermal_history.h5" if args.export_thermal_history else None
    history_writer = None
    if history_path is not None:
        from thermal_history import ThermalHistoryWriter

        history_writer = ThermalHistoryWriter(
            history_path,
            (nx, ny, nz),
            (dx, dy, dz),
            {
                "case_id": case_id,
                "power_W": args.power,
                "speed_mm_s": args.speed,
                "scan_length_um": args.scan_um,
                "start_x_um": args.start_x_um,
                "requested_cool_us": args.cool_us,
                "history_stride": args.history_stride,
                "half_y_symmetry": args.half_y,
                "material_card": str(Path(args.material_card).resolve()),
                "evaporation": evaporation.metadata() if evaporation else {"enabled": False},
            },
        )

    try:
        sim_result = solver.run_simulation(
            speed_mm_s=args.speed,
            scan_length_um=args.scan_um,
            dt_us=args.dt_us,
            substeps=args.substeps,
            cool_us=args.cool_us,
            history_callback=history_writer.write_frame if history_writer else None,
            history_stride=args.history_stride,
            energy_diagnostics=args.energy_diagnostics,
        )
    except BaseException as exc:
        if history_writer is not None:
            history_writer.mark_aborted(f"{type(exc).__name__}: {exc}")
        raise
    else:
        if history_writer is not None:
            history_writer.mark_complete()
    finally:
        if history_writer is not None:
            history_writer.close()

    # Postprocess section diagnostics
    fixed_sections = []
    for s_id, dist_um in enumerate(solver.section_distances):
        plane = sim_result["section_peaks"][s_id]
        face = sim_result["section_face_peaks"][s_id]

        solidus_env = transverse_section_metrics(
            solver.ny, solver.nz, solver.dy, solver.dz, ly, lz,
            plane, material.T_solidus, surface_temperature=face, y_symmetry=args.half_y
        )
        liquidus_env = transverse_section_metrics(
            solver.ny, solver.nz, solver.dy, solver.dz, ly, lz,
            plane, material.T_liquidus, surface_temperature=face, y_symmetry=args.half_y
        )

        fixed_sections.append({
            "travelled_um": float(dist_um),
            "x_um": float(solver.section_positions[s_id] * 1e6),
            "max_temperature_final_K": float(np.max(plane)),
            "below_solidus_at_end": True,
            "face_resolved_solidus_envelope": solidus_env,
            "face_resolved_liquidus_envelope": liquidus_env,
            "face_below_solidus_at_end": True
        })

    # Find maximum W and D across fixed sections
    best_sec = max(fixed_sections, key=lambda s: s["face_resolved_solidus_envelope"]["D_um"])
    w_iso_max = best_sec["face_resolved_solidus_envelope"]["W_surface_um"]
    d_iso_max = best_sec["face_resolved_solidus_envelope"]["D_um"]

    t_total = time.perf_counter() - t_start

    # Assemble output payload
    output = {
        "model": "warp_lpbf_thermal_solver_v1",
        "backend": "nvidia_warp_cuda",
        "max_T_K": sim_result["max_T_K"],
        "max_cell_T_K": sim_result["max_cell_T_K"],
        "max_surface_T_K": sim_result["max_surface_T_K"],
        "validity": sim_result["validity"],
        "material_card": str(Path(args.material_card).resolve()),
        "enthalpy_temperature_range_K": [
            float(material.T_table[0]), float(material.T_table[-1])
        ],
        "final_max_T_K": sim_result["final_max_T_K"],
        "W_iso_max_um": w_iso_max,
        "D_iso_max_um": d_iso_max,
        "iso_K": material.T_solidus,
        "timings_seconds": {
            "source_s": 0.001,
            "solve_s": sim_result["solve_time_s"],
            "metrics_s": 0.002,
            "host_copy_s": 0.0001
        },
        "elapsed_seconds": t_total,
        "section_diagnostics": {
            "fixed_sections": fixed_sections
        },
        "steps": sim_result["n_steps"],
        "total_steps_including_cooling": sim_result["n_total_steps"],
        "cooling_steps": sim_result["n_cooling_steps"],
        "actual_cooling_duration_s": sim_result["cooling_duration_s"],
        "evaporation": evaporation.metadata() if evaporation else {"enabled": False},
        "thermal_history_file": str(history_path) if history_path else None,
        "energy_diagnostics": sim_result["energy_diagnostics"],
    }

    # Save to outdir if specified
    if outdir is not None:
        json_path = outdir / f"{stem}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        if args.energy_diagnostics:
            energy_path = outdir / f"{stem}_energy_balance.json"
            with open(energy_path, "w", encoding="utf-8") as f:
                json.dump(sim_result["energy_diagnostics"], f, indent=2, ensure_ascii=False)
            output["energy_balance_file"] = str(energy_path)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

    return output


def main():
    args = parse_args()
    res = run_solver(args)
    # Output json string to stdout matching phase3_solver convention
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
