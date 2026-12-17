#!/usr/bin/env python3
"""
Batch full-domain energy budget diagnostics for all 73 bare-plate Ti-6Al-4V tracks
(Train-47 + Val-12 calibrated parameters; Holdout-14 locked M3 predictions).

Uses the built-in float64 `energy_diagnostics=True` path in `warp_solver.py`
without modifying solver physics or numerics (dx=5 um, dt=1 us, substeps=8).

Usage (place this folder inside your project ROOT, just like evap_ablation_5tracks/):
    python run_energy_budget_73.py --subset pilot3     # 3-track sanity check (~5 s)
    python run_energy_budget_73.py --subset all        # all 73 tracks (~2 min)
    python run_energy_budget_73.py --root /path/to/ROOT --subset all
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

KEYS = ("eta", "chi", "H_um", "kappa_v")
PILOT3_CASES = ("P50_V1700", "P150_V2000", "P300_V2300")


def _safe_float(x):
    if x is None:
        return None
    val = float(x)
    return val if math.isfinite(val) else None


def load_split_pq(root: Path) -> dict:
    """Load target contour shape exponents (p, q) from ROOT/data-pure/splits/*.csv if available."""
    pq_map = {}
    splits_dir = root / "data-pure" / "splits"
    if not splits_dir.exists():
        return pq_map
    for csv_path in sorted(splits_dir.glob("*.csv")):
        try:
            with csv_path.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    cid = r.get("case_id")
                    if cid and "p" in r and "q" in r and r["p"] != "" and r["q"] != "":
                        pq_map[cid] = (float(r["p"]), float(r["q"]))
        except Exception:
            continue
    return pq_map


def lookup_archived_lz(root: Path, case_id: str):
    """Use the exact archived domain_lz_um for dev tracks when available."""
    for folder in ("cal_train47", "cal_val12"):
        p = root / "data-pure" / folder / "cases" / f"{case_id}.json"
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                lz = data.get("best", {}).get("result", {}).get("domain_lz_um")
                if lz is not None:
                    return float(lz)
            except Exception:
                pass
    return None


def main():
    parser = argparse.ArgumentParser(description="Run 73-track GPU-FVM energy budget diagnostics.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root containing pure-final/ and data-pure/ (default: parent of this script folder).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "energy_budget_73_input.csv",
        help="Input CSV with 73 tracks and (eta, chi, H_um, kappa_v).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Output directory for CSV, JSONL, and summary JSON.",
    )
    parser.add_argument(
        "--subset",
        choices=("all", "dev59", "holdout14", "pilot3"),
        default="all",
        help="Which subset of tracks to run.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files if present.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    patch_dir = root / "pure-final" / "stage20_composite_bo" / "v2_composite_bo_patch"
    if not patch_dir.exists():
        raise FileNotFoundError(
            f"Cannot find {patch_dir}. Pass --root pointing to your project root "
            f"(the parent of pure-final/ and data-pure/)."
        )
    sys.path.insert(0, str(patch_dir))
    import run_composite_calibration as stage21

    with args.input.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if args.subset == "dev59":
        rows = [r for r in rows if r["subset"] in ("Train-47", "Val-12")]
    elif args.subset == "holdout14":
        rows = [r for r in rows if r["subset"] == "Holdout-14"]
    elif args.subset == "pilot3":
        rows = [r for r in rows if r["case_id"] in PILOT3_CASES]

    if not rows:
        raise ValueError(f"No rows selected for subset={args.subset} from {args.input}")

    tag = args.subset
    out_csv = out_dir / f"energy_budget_{tag}_results.csv"
    out_jsonl = out_dir / f"energy_budget_{tag}_raw.jsonl"
    out_summary = out_dir / f"energy_budget_{tag}_summary.json"
    if not args.overwrite and (out_csv.exists() or out_jsonl.exists()):
        raise FileExistsError(
            f"Output already exists in {out_dir}. Pass --overwrite or a different --out-dir."
        )

    pq_map = load_split_pq(root)
    ev = stage21.WarpEvaluatorFinal(root)
    assert tuple(ev.numerics[k] for k in ("grid_um", "dt_us", "substeps")) == (5, 1, 8), (
        f"Unexpected numerics: {ev.numerics}"
    )
    assert ev.production_profile["enthalpy_temperature_range_K"][-1] == 8000, (
        f"Unexpected enthalpy table cap: {ev.production_profile}"
    )

    solver_type = ev.Solver
    captured = {}

    def solver_factory(**kwargs):
        solver = solver_type(**kwargs)
        original = solver.run_simulation

        def solve(**options):
            options["energy_diagnostics"] = True
            t0 = time.perf_counter()
            try:
                res = original(**options)
                captured.update(
                    energy_diagnostics=res.get("energy_diagnostics"),
                    n_steps=int(res["n_steps"]),
                    n_total_steps=int(res["n_total_steps"]),
                    n_cooling_steps=int(res["n_cooling_steps"]),
                    dt_us=float(options.get("dt_us", ev.numerics["dt_us"])),
                    scan_length_um=float(options.get("scan_length_um", 1000.0)),
                    max_cell_T_K=_safe_float(res.get("max_cell_T_K")),
                    max_surface_T_K=_safe_float(res.get("max_surface_T_K")),
                    solve_time_s=_safe_float(res.get("solve_time_s")),
                )
                return res
            except Exception as exc:
                ev.wp.synchronize()
                diag = getattr(exc, "diagnostics", {}) or {}
                captured.update(
                    diag=diag,
                    max_surface_T_K=_safe_float(diag.get("max_surface_T_K")),
                    max_cell_T_K=_safe_float(solver.global_temperature_peak.numpy()[0]),
                )
                raise
            finally:
                captured.update(
                    clamp=int(solver.lookup_status.numpy()[0]),
                    wall_seconds=time.perf_counter() - t0,
                )

        solver.run_simulation = solve
        return solver

    ev.Solver = solver_factory

    t_start = time.perf_counter()
    records = []

    with out_jsonl.open("w", encoding="utf-8") as jf, out_csv.open(
        "w", encoding="utf-8-sig", newline=""
    ) as cf:
        writer = None
        for idx, r in enumerate(rows, start=1):
            cid = r["case_id"]
            p_w = float(r["P_W"])
            v_mm_s = float(r["V_mm_s"])
            prm = {k: float(r[k]) for k in KEYS}

            lz = lookup_archived_lz(root, cid)
            if lz is None:
                lz = float(stage21.choose_safe_lz_um(prm["H_um"]))

            p_exp, q_exp = pq_map.get(cid, (2.0, 2.0))
            eval_row = dict(
                case_id=cid,
                P_W=p_w,
                V_mm_s=v_mm_s,
                W_um=float(r["W_um"]),
                D_um=float(r["D_um"]),
                p=p_exp,
                q=q_exp,
            )

            captured.clear()
            res = ev.evaluate(eval_row, prm, domain_lz_um=lz)
            ed = captured.get("energy_diagnostics") or {}
            terms = ed.get("terms_J") or {}
            mult = float(ed.get("full_symmetric_domain_multiplier_if_applicable", 2.0))

            n_scan_steps = captured.get("n_steps")
            dt_us = captured.get("dt_us", float(ev.numerics["dt_us"]))
            t_scan_s = (n_scan_steps * dt_us * 1e-6) if n_scan_steps is not None else None
            e_inc_j = (p_w * t_scan_s) if t_scan_s is not None else None

            def full_j(key):
                return (float(terms[key]) * mult) if key in terms else None

            e_surf = full_j("surface_input")
            e_vol = full_j("volume_input")
            e_abs = (e_surf + e_vol) if (e_surf is not None and e_vol is not None) else None
            e_evap = full_j("evaporation_loss")
            e_conv_top = full_j("top_convection_loss")
            e_conv_x = full_j("x_convection_loss")
            e_conv_y = full_j("y_outer_convection_loss")
            e_cond_bot = full_j("bottom_conduction_loss")
            e_bnd_other = (
                (e_conv_x + e_conv_y + e_cond_bot)
                if None not in (e_conv_x, e_conv_y, e_cond_bot)
                else None
            )
            e_moment = full_j("top_moment_correction")
            delta_u = (
                float(ed["stored_energy_change_J"]) * mult
                if "stored_energy_change_J" in ed
                else None
            )
            res_j = (
                float(ed["energy_balance_residual_J"]) * mult
                if "energy_balance_residual_J" in ed
                else None
            )
            res_rel = _safe_float(ed.get("energy_balance_residual_relative"))

            eta = prm["eta"]
            chi = prm["chi"]
            eta_eff = eta * (1.0 - 0.45 * chi)

            eta_source = (e_abs / e_inc_j) if (e_abs is not None and e_inc_j) else None
            f_evap_inc = (e_evap / e_inc_j) if (e_evap is not None and e_inc_j) else None
            f_evap_abs = (e_evap / e_abs) if (e_evap is not None and e_abs) else None
            f_conv_abs = (e_conv_top / e_abs) if (e_conv_top is not None and e_abs) else None
            eta_net_in = (
                ((e_abs - e_evap - e_conv_top) / e_inc_j)
                if None not in (e_abs, e_evap, e_conv_top, e_inc_j) and e_inc_j > 0
                else None
            )
            eta_stored = (delta_u / e_inc_j) if (delta_u is not None and e_inc_j) else None

            tc = captured.get("max_cell_T_K")
            ts = captured.get("max_surface_T_K")

            rec = dict(
                case_id=cid,
                subset=r["subset"],
                regime=r["regime"],
                param_source=r["param_source"],
                status=res.get("status"),
                P_W=p_w,
                V_mm_s=v_mm_s,
                P_sqrtV=float(r["P_sqrtV"]),
                W_exp_um=float(r["W_um"]),
                D_exp_um=float(r["D_um"]),
                D_over_W=float(r["D_over_W"]),
                eta=eta,
                chi=chi,
                H_um=prm["H_um"],
                kappa_v=prm["kappa_v"],
                domain_lz_um=lz,
                n_scan_steps=n_scan_steps,
                dt_us=dt_us,
                t_scan_s=t_scan_s,
                domain_multiplier=mult,
                E_inc_J=e_inc_j,
                E_surf_J=e_surf,
                E_vol_J=e_vol,
                E_abs_J=e_abs,
                E_evap_J=e_evap,
                E_conv_top_J=e_conv_top,
                E_conv_x_J=e_conv_x,
                E_conv_y_J=e_conv_y,
                E_cond_bot_J=e_cond_bot,
                E_boundary_other_J=e_bnd_other,
                E_top_moment_diag_J=e_moment,
                delta_U_J=delta_u,
                energy_residual_J=res_j,
                energy_residual_rel=res_rel,
                eta_source=eta_source,
                eta_source_minus_eta=(eta_source - eta) if eta_source is not None else None,
                f_evap_inc=f_evap_inc,
                f_evap_abs=f_evap_abs,
                f_conv_abs=f_conv_abs,
                eta_net_in=eta_net_in,
                eta_stored=eta_stored,
                eta_eff_c045=eta_eff,
                eta_eff_minus_net_in=(eta_eff - eta_net_in) if eta_net_in is not None else None,
                T_surf_max_K=ts,
                T_cell_max_K=tc,
                inversion_K=(tc - ts) if (tc is not None and ts is not None) else None,
                W_pred_um=_safe_float(res.get("W_pred_um")),
                D_pred_um=_safe_float(res.get("D_pred_um")),
                errW_pct=_safe_float(res.get("W_error_pct")),
                errD_pct=_safe_float(res.get("D_error_pct")),
                lookup_clamped=int(captured.get("clamp", 0) > 0),
                solve_time_s=captured.get("solve_time_s"),
                wall_seconds=captured.get("wall_seconds"),
            )

            records.append(rec)
            if writer is None:
                writer = csv.DictWriter(cf, list(rec.keys()))
                writer.writeheader()
            writer.writerow(rec)
            cf.flush()

            jf.write(
                json.dumps(
                    stage21._native(
                        dict(
                            case_id=cid,
                            subset=r["subset"],
                            params=prm,
                            domain_lz_um=lz,
                            status=res.get("status"),
                            energy_diagnostics=ed,
                            record=rec,
                        )
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
            jf.flush()

            print(
                f"[{idx:02d}/{len(rows):02d}] {cid:10s} ({r['subset']:10s}) "
                f"status={rec['status']} "
                f"eta={eta:.3f} eta_src={eta_source:.3f} "
                f"f_evap_abs={100*(f_evap_abs or 0):.1f}% "
                f"eta_net={eta_net_in:.3f} eta_eff={eta_eff:.3f} "
                f"res_rel={res_rel:.2e}",
                flush=True,
            )

    # Compute summary diagnostics
    # WarpEvaluatorFinal returns "complete" for a valid solve and "failed" otherwise.
    ok = [x for x in records if x["status"] == "complete" and x["eta_net_in"] is not None]
    cond = [x for x in ok if x["regime"] == "conduction"]
    trans = [x for x in ok if x["regime"] == "transition"]

    def _med(arr, key):
        vals = [x[key] for x in arr if x[key] is not None]
        return float(np.median(vals)) if vals else None

    eff_arr = np.array([x["eta_eff_c045"] for x in ok], dtype=float)
    net_arr = np.array([x["eta_net_in"] for x in ok], dtype=float)
    pearson_r = float(np.corrcoef(eff_arr, net_arr)[0, 1]) if len(ok) >= 2 else None
    mae_eff_net = float(np.mean(np.abs(eff_arr - net_arr))) if len(ok) >= 1 else None
    bias_eff_net = float(np.mean(eff_arr - net_arr)) if len(ok) >= 1 else None

    summary = dict(
        subset=args.subset,
        n_total=len(records),
        n_ok=len(ok),
        wall_seconds=time.perf_counter() - t_start,
        device=ev.wp.get_device("cuda:0").name,
        numerics={**ev.numerics, "energy_diagnostics": True},
        max_abs_energy_residual_rel=max(
            (abs(x["energy_residual_rel"]) for x in ok if x["energy_residual_rel"] is not None),
            default=None,
        ),
        max_abs_eta_source_diff=max(
            (abs(x["eta_source_minus_eta"]) for x in ok if x["eta_source_minus_eta"] is not None),
            default=None,
        ),
        conduction_median_f_evap_abs=_med(cond, "f_evap_abs"),
        transition_median_f_evap_abs=_med(trans, "f_evap_abs"),
        conduction_median_eta_net_in=_med(cond, "eta_net_in"),
        transition_median_eta_net_in=_med(trans, "eta_net_in"),
        eta_eff_vs_eta_net_in=dict(
            pearson_r=pearson_r,
            mae=mae_eff_net,
            mean_bias_eff_minus_net=bias_eff_net,
        ),
    )
    out_summary.write_text(json.dumps(stage21._native(summary), indent=2, allow_nan=False), encoding="utf-8")
    print("\n=== Energy Budget Summary ===")
    print(json.dumps(stage21._native(summary), indent=2))
    print(f"Results saved to: {out_csv}")


if __name__ == "__main__":
    main()
