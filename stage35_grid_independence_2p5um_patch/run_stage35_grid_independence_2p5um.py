"""Stage 35: Fast 5.0 um vs. 2.5 um Grid-Independence Verification (~1 Minute on RTX 3090).

Evaluates 4 representative clean-73 cases (2 shallow conduction + 2 deep transition)
using exact Stage 34 (data-pure) M4-v2 out-of-sample parameters on the IDENTICAL
full production domain (1400 x 200 x 400 um, half-domain):

  Shallow Conduction (2 cases):
    1. P100_V3500 (CV-47)      : D_exp = 14.06 um  (2.81 -> 5.62 vertical cells)
    2. P150_V3200 (Holdout-14) : D_exp = 26.85 um  (5.37 -> 10.74 vertical cells)
  Deep Transition (2 cases):
    3. P400_V2900 (Holdout-14) : D_exp = 68.95 um  (13.79 -> 27.58 vertical cells)
    4. P500_V2600 (CV-47)      : D_exp = 110.54 um (22.11 -> 44.22 vertical cells)

CFL-consistent refinement from dx = 5.0 um to dx = 2.5 um (r = 2.0):
  - Spatial grid:  280 x 40 x 80  ->  560 x 80 x 160  (8x cells, ~0.16 GB VRAM)
  - Time stepping: dt_us -> dt_us / 2.0,  substeps -> substeps * 2
    * Exact 4x reduction in explicit RK2 diffusion substep (dt_sub proportional to dx^2)
    * Exact 2x reduction in beam-travel-per-macro-step (preserves identical V*dt/dx)
  - Analytical heat source (`FiniteDepthDualChannelSourceFinal`) automatically recomputes
    exact cell-layer `depth_weights`, half-domain Gaussian `erf` integrals, and exact
    top half-cell Kirchhoff first-moment correction (`moment_per_area_factor`) at 2.5 um.
  - Zero modifications to `Solver_runner/Solver/warp_solver.py` or material cards.

Usage (from project root .):
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    conda run --no-capture-output -n pytorch-gpu python -B stage35_grid_independence_2p5um_patch/run_stage35_grid_independence_2p5um.py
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
    clean_depth_width_profile,
    contour_points_um,
    shape_error,
    target_area_fill_factor,
    transverse_section_metrics,
)
from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal
from pilot_optimizer_final import _native

_INTEGRATE = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def find_project_root(explicit_root: str | None) -> Path:
    if explicit_root:
        return Path(explicit_root).resolve()
    for cand in [Path.cwd(), PATCH_DIR.parent, PATCH_DIR]:
        if (cand / "Solver_runner/Solver/warp_solver.py").exists():
            return cand.resolve()
    raise FileNotFoundError(
        "Cannot locate Solver_runner/Solver/warp_solver.py; pass --project-root explicitly."
    )


def contour_to_contour_l1_pct(
    d_coarse: np.ndarray,
    w_coarse: np.ndarray,
    d_fine: np.ndarray,
    w_fine: np.ndarray,
) -> float:
    """Area-normalized L1 contour discrepancy (%) between 5.0 um and 2.5 um simulated profiles."""
    end = max(float(d_coarse[-1]), float(d_fine[-1]))
    s = np.linspace(0.0, end, 251)
    wc = np.interp(s, d_coarse, w_coarse, left=float(w_coarse[0]), right=0.0)
    wf = np.interp(s, d_fine, w_fine, left=float(w_fine[0]), right=0.0)
    area_fine = max(float(_INTEGRATE(wf, s)), 1e-12)
    return float(100.0 * _INTEGRATE(np.abs(wc - wf), s) / area_fine)


class GridIndependenceEvaluator:
    def __init__(self, project_root: Path, *, r_surface_um: float = 28.9025, domain_lz_um: float = 400.0) -> None:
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
        self.domain_lz_um = float(domain_lz_um)

    def run_grid(self, case: dict[str, Any], grid_um: float) -> dict[str, Any]:
        started = time.perf_counter()
        source, solver = None, None
        base_grid_um = float(self.numerics["grid_um"])
        refine_r = base_grid_um / float(grid_um)  # 1.0 at 5.0 um, 2.0 at 2.5 um

        # Exact CFL scaling: dt_sub scales as r^-2; macro dt_us scales as r^-1; substeps scales as r
        base_dt_us = float(self.numerics["dt_us"])
        base_substeps = int(self.numerics["substeps"])
        dt_us = base_dt_us / refine_r
        substeps = int(round(base_substeps * refine_r))
        # Ensure exact r^2 diffusion substep refinement even if refine_r is non-integer
        target_dt_sub = (base_dt_us / base_substeps) / (refine_r ** 2)
        while (dt_us / substeps) > target_dt_sub * (1.0 + 1e-9):
            substeps += 1

        domain_um = [
            float(self.numerics["domain_um"][0]),
            float(self.numerics["domain_um"][1]),
            float(self.domain_lz_um),
        ]
        shape = [int(round(dim / float(grid_um))) for dim in domain_um]
        for dim, n_dim in zip(domain_um, shape):
            if not math.isclose(n_dim * float(grid_um), dim, abs_tol=1e-6):
                raise ValueError(f"Domain {dim} um is not an integer multiple of grid_um={grid_um}")

        spacing = float(grid_um) * 1e-6
        prm = case["params"]
        config = {
            "predicted_at_this_case": {
                "eta": float(prm["eta"]),
                "chi": float(prm["chi"]),
                "H_um": float(prm["H_um"]),
                "kappa_v": float(prm["kappa_v"]),
            },
            "fixed_params": {
                "surface_radius_um": self.r_surface_um,
                "a_x_um": self.r_surface_um,
                "depth_kernel": "taper_power",
                "kernel_param": 1.5,
            },
        }

        try:
            source = FiniteDepthDualChannelSourceFinal(
                float(case["P_W"]), config, spacing, spacing, spacing, *shape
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
            result = solver.run_simulation(
                speed_mm_s=float(case["V_mm_s"]),
                scan_length_um=self.numerics["scan_length_um"],
                dt_us=dt_us,
                substeps=substeps,
                energy_diagnostics=False,
                temperature_diagnostics=True,
            )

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
            if not (math.isfinite(w) and math.isfinite(d) and w > 0.0 and d > 0.0):
                raise RuntimeError(f"Non-physical melt pool at grid_um={grid_um}: W={w}, D={d}")

            w_tgt, d_tgt = float(case["W_um"]), float(case["D_um"])
            ew = 100.0 * (w / w_tgt - 1.0)
            ed = 100.0 * (d / d_tgt - 1.0)
            ep = shape_error(best["profile_depth_um"], best["profile_width_um"], case, d_sim_um=d)
            d_clean, w_clean = clean_depth_width_profile(
                best["profile_depth_um"], best["profile_width_um"], d_true_um=d
            )
            phi_sim = area_fill_factor(best)
            phi_tgt = target_area_fill_factor(float(case["p"]), float(case["q"]))
            tc = float(result["max_cell_T_K"])
            ts = float(result["max_surface_T_K"])

            return {
                "case_id": case["case_id"],
                "group": case["group"],
                "split": case["split"],
                "grid_um": float(grid_um),
                "grid_shape": shape,
                "n_cells": int(shape[0] * shape[1] * shape[2]),
                "dt_us": dt_us,
                "substeps": substeps,
                "dt_sub_us": dt_us / substeps,
                "W_target_um": w_tgt,
                "D_target_um": d_tgt,
                "W_pred_um": w,
                "D_pred_um": d,
                "errW_pct": ew,
                "errD_pct": ed,
                "errProf_pct": ep,
                "fill_sim": phi_sim,
                "fill_target": phi_tgt,
                "T_cell_K": tc,
                "T_surf_K": ts,
                "inversion_K": tc - ts,
                "best_section_um": float(section),
                "solve_time_s": float(result["solve_time_s"]),
                "wall_elapsed_s": time.perf_counter() - started,
                "clean_depth_um": d_clean.tolist(),
                "clean_width_um": w_clean.tolist(),
                "contour_y_depth_um": contour_points_um(best),
            }
        finally:
            del source, solver
            gc.collect()
            self.wp.synchronize_device("cuda:0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 35: Fast 5.0 vs. 2.5 um Grid-Independence Check.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--cases-json", type=str, default=str(PATCH_DIR / "stage35_cases_m4v2.json"))
    parser.add_argument("--out-dir", type=str, default="data-pure/grid_independence_2p5um")
    parser.add_argument("--r-surface-um", type=float, default=28.9025)
    parser.add_argument("--domain-lz-um", type=float, default=400.0)
    args = parser.parse_args()

    root = find_project_root(args.project_root)
    cases = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluator = GridIndependenceEvaluator(root, r_surface_um=args.r_surface_um, domain_lz_um=args.domain_lz_um)
    t_all = time.perf_counter()

    paired_rows: list[dict[str, Any]] = []
    detailed_runs: list[dict[str, Any]] = []

    print("==================== STAGE 35: 5.0 um vs. 2.5 um GRID INDEPENDENCE (4 CASES) ====================")
    for idx, case in enumerate(cases, 1):
        cid = case["case_id"]
        print(f"\n[{idx}/{len(cases)}] {cid} ({case['group']}, {case['split']} | D_exp={case['D_um']:.2f} um, W_exp={case['W_um']:.2f} um)")

        r50 = evaluator.run_grid(case, 5.0)
        ref = case["ref_stage34_5um"]
        parity_dw = abs(r50["W_pred_um"] - ref["W_pred_um"])
        parity_dd = abs(r50["D_pred_um"] - ref["D_pred_um"])
        print(
            f"  dx=5.0 um ({r50['grid_shape']}, dt_sub={r50['dt_sub_us']:.4f} us): "
            f"W={r50['W_pred_um']:6.2f} ({r50['errW_pct']:+5.2f}%), D={r50['D_pred_um']:6.2f} ({r50['errD_pct']:+5.2f}%), "
            f"Prof={r50['errProf_pct']:5.2f}%, Tc={r50['T_cell_K']:.0f}K, Ts={r50['T_surf_K']:.0f}K | "
            f"solve={r50['solve_time_s']:.2f}s  [Stage34 parity: dW={parity_dw:.2e}, dD={parity_dd:.2e}]"
        )

        r25 = evaluator.run_grid(case, 2.5)
        print(
            f"  dx=2.5 um ({r25['grid_shape']}, dt_sub={r25['dt_sub_us']:.4f} us): "
            f"W={r25['W_pred_um']:6.2f} ({r25['errW_pct']:+5.2f}%), D={r25['D_pred_um']:6.2f} ({r25['errD_pct']:+5.2f}%), "
            f"Prof={r25['errProf_pct']:5.2f}%, Tc={r25['T_cell_K']:.0f}K, Ts={r25['T_surf_K']:.0f}K | "
            f"solve={r25['solve_time_s']:.2f}s"
        )

        dw_grid_um = r50["W_pred_um"] - r25["W_pred_um"]
        dd_grid_um = r50["D_pred_um"] - r25["D_pred_um"]
        dw_grid_pct = 100.0 * dw_grid_um / r25["W_pred_um"]
        dd_grid_pct = 100.0 * dd_grid_um / r25["D_pred_um"]
        c2c_l1 = contour_to_contour_l1_pct(
            np.asarray(r50["clean_depth_um"]),
            np.asarray(r50["clean_width_um"]),
            np.asarray(r25["clean_depth_um"]),
            np.asarray(r25["clean_width_um"]),
        )
        speedup = r25["solve_time_s"] / max(r50["solve_time_s"], 1e-6)

        print(
            f"  --> Grid Diff (5.0 - 2.5): dW={dw_grid_um:+.2f} um ({dw_grid_pct:+.2f}%), "
            f"dD={dd_grid_um:+.2f} um ({dd_grid_pct:+.2f}%), Contour-L1={c2c_l1:.2f}%, "
            f"dTc={r50['T_cell_K']-r25['T_cell_K']:+.1f}K, dTs={r50['T_surf_K']-r25['T_surf_K']:+.1f}K, "
            f"Speedup={speedup:.1f}x"
        )

        detailed_runs.extend([r50, r25])
        paired_rows.append({
            "case_id": cid,
            "group": case["group"],
            "split": case["split"],
            "P_W": case["P_W"],
            "V_mm_s": case["V_mm_s"],
            "W_exp_um": round(case["W_um"], 2),
            "D_exp_um": round(case["D_um"], 2),
            "cells_D_5um": round(case["D_um"] / 5.0, 2),
            "cells_D_2p5um": round(case["D_um"] / 2.5, 2),
            "W_5um": round(r50["W_pred_um"], 2),
            "W_2p5um": round(r25["W_pred_um"], 2),
            "dW_grid_um": round(dw_grid_um, 2),
            "dW_grid_pct": round(dw_grid_pct, 2),
            "D_5um": round(r50["D_pred_um"], 2),
            "D_2p5um": round(r25["D_pred_um"], 2),
            "dD_grid_um": round(dd_grid_um, 2),
            "dD_grid_pct": round(dd_grid_pct, 2),
            "Prof_vs_Exp_5um_pct": round(r50["errProf_pct"], 2),
            "Prof_vs_Exp_2p5um_pct": round(r25["errProf_pct"], 2),
            "Contour_5_vs_2p5_L1_pct": round(c2c_l1, 2),
            "fill_5um": round(r50["fill_sim"], 3),
            "fill_2p5um": round(r25["fill_sim"], 3),
            "T_cell_5um_K": round(r50["T_cell_K"], 1),
            "T_cell_2p5um_K": round(r25["T_cell_K"], 1),
            "dT_cell_K": round(r50["T_cell_K"] - r25["T_cell_K"], 1),
            "T_surf_5um_K": round(r50["T_surf_K"], 1),
            "T_surf_2p5um_K": round(r25["T_surf_K"], 1),
            "dT_surf_K": round(r50["T_surf_K"] - r25["T_surf_K"], 1),
            "solve_5um_s": round(r50["solve_time_s"], 2),
            "solve_2p5um_s": round(r25["solve_time_s"], 2),
            "speedup_5_over_2p5": round(speedup, 1),
            "stage34_parity_dW_um": round(parity_dw, 5),
            "stage34_parity_dD_um": round(parity_dd, 5),
        })

    # Write CSV
    csv_path = out_dir / "grid_independence_5p0_vs_2p5_um.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    # Write Markdown summary
    total_wall = time.perf_counter() - t_all
    md_lines = [
        "# Stage 35: 5.0 um vs. 2.5 um Spatial Grid-Independence Verification",
        "",
        f"- **Total Wall Time**: `{total_wall:.2f} s` (4 cases x 2 grids on identical `1400 x 200 x 400 um` domain).",
        f"- **CFL Refinement**: `dx: 5.0 -> 2.5 um` (`8x` cells), `dt_us -> dt_us/2`, `substeps -> 2*substeps` (`4x` finer diffusion substep).",
        "",
        "| Case | Regime (Split) | $D_{\\text{exp}}$ (um) | $W_{5.0}$ / $W_{2.5}$ ($\Delta W$) | $D_{5.0}$ / $D_{2.5}$ ($\Delta D$) | Contour 5 vs 2.5 L1 | Prof vs Exp (5.0 / 2.5) | $\\Delta T_{\\text{surf}}$ (K) | Time 5.0 / 2.5 (Speedup) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in paired_rows:
        md_lines.append(
            f"| `{r['case_id']}` | `{r['group']}` ({r['split']}) | {r['D_exp_um']:.2f} | "
            f"{r['W_5um']:.2f} / {r['W_2p5um']:.2f} ({r['dW_grid_um']:+.2f} um, {r['dW_grid_pct']:+.2f}%) | "
            f"{r['D_5um']:.2f} / {r['D_2p5um']:.2f} ({r['dD_grid_um']:+.2f} um, {r['dD_grid_pct']:+.2f}%) | "
            f"{r['Contour_5_vs_2p5_L1_pct']:.2f}% | "
            f"{r['Prof_vs_Exp_5um_pct']:.2f}% / {r['Prof_vs_Exp_2p5um_pct']:.2f}% | "
            f"{r['dT_surf_K']:+.1f} K | "
            f"{r['solve_5um_s']:.2f}s / {r['solve_2p5um_s']:.2f}s ({r['speedup_5_over_2p5']:.1f}x) |"
        )
    md_path = out_dir / "grid_independence_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Write full JSON
    json_path = out_dir / "grid_independence_5p0_vs_2p5_um.json"
    json_path.write_text(
        json.dumps(
            _native({
                "protocol": "stage35_grid_independence_5p0_vs_2p5_um",
                "total_wall_s": round(total_wall, 2),
                "paired_summary": paired_rows,
                "detailed_runs": detailed_runs,
            }),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[DONE] Stage 35 completed in {total_wall:.2f} s -> {out_dir}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
