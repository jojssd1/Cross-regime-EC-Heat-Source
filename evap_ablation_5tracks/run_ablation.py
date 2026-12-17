import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / 'pure-final/stage20_composite_bo/v2_composite_bo_patch'))
import run_composite_calibration as stage21
import composite_forward_optimizer as opt

CASES = ('P50_V1700', 'P150_V2000', 'P300_V2300', 'P500_V2900', 'P200_V800')
KEYS = ('eta', 'chi', 'H_um', 'kappa_v')


def save(name, data):
    (OUT / name).write_text(json.dumps(stage21._native(data), indent=2, allow_nan=False), encoding='utf-8')


def main():
    start = time.perf_counter()
    with (ROOT/'data-pure/splits/inner_train_47.csv').open(encoding='utf-8-sig') as f:
        targets = {r['case_id']: r for r in csv.DictReader(f) if r['case_id'] in CASES}
    assert set(targets) == set(CASES)
    ev = stage21.WarpEvaluatorFinal(ROOT)
    assert tuple(ev.numerics[k] for k in ('grid_um', 'dt_us', 'substeps')) == (5, 1, 8)
    assert ev.production_profile['enthalpy_temperature_range_K'][-1] == 8000
    solver_type, evap_on = ev.Solver, ev.evaporation
    trace = {}

    def solver_factory(**kwargs):
        solver = solver_type(**kwargs)
        original = solver.run_simulation

        def solve(**options):
            t0 = time.perf_counter()
            try:
                res = original(**options)
                trace.update(cell=res['max_cell_T_K'], surf=res['max_surface_T_K'])
                return res
            except Exception as exc:
                ev.wp.synchronize()
                diag = getattr(exc, 'diagnostics', {}) or {}
                trace.update(diag=diag, surf=diag.get('max_surface_T_K'),
                             cell=float(solver.global_temperature_peak.numpy()[0]))
                raise
            finally:
                trace.update(clamp=int(solver.lookup_status.numpy()[0]), seconds=time.perf_counter()-t0)

        solver.run_simulation = solve
        return solver

    ev.Solver = solver_factory
    opt._thermal_penalty_vec = lambda tc, ts: 0.25 * np.maximum(0.0, tc - ts - 200.0) / 500.0
    counts = {}
    with (OUT/'trials.jsonl').open('x', encoding='utf-8') as log, (OUT/'evap_ablation_summary.csv').open('x', encoding='utf-8-sig', newline='') as cf:
        writer = None

        def evaluate(row, prm, lz, arm):
            trace.clear()
            res = ev.evaluate(row, prm, domain_lz_um=lz)
            res['trace'] = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k,v in trace.items()}
            log.write(json.dumps(stage21._native(dict(case_id=row['case_id'], arm=arm, params=prm,
                                                     domain_lz_um=lz, result=res)), allow_nan=False)+'\n')
            log.flush()
            print(row['case_id'], arm, res['status'], 'Ts=', trace.get('surf'), 'WDL1=', res.get('objectives'), flush=True)
            return res

        def summarize(row, arm, prm, ref, lz, res):
            nonlocal writer
            tr = res.get('trace', {})
            first = (tr.get('diag', {}).get('first_violation') or {}).get('kind', '')
            tc, ts = tr.get('cell'), tr.get('surf')
            peak = max((x for x in (tc,ts) if x is not None), default=0)
            scores = res.get('objectives')
            clamped = tr.get('clamp', 0)>0
            record = dict(case_id=row['case_id'], arm=arm, status=res['status'], **{k:prm.get(k) for k in KEYS},
                          delta_eta=prm['eta']-ref['eta'] if prm else None, domain_lz_um=lz,
                          T_surf_max_K=ts, T_cell_max_K=tc, inversion_K=tc-ts if tc is not None and ts is not None else None,
                          W_target_um=row['W_um'], D_target_um=row['D_um'], p=row['p'], q=row['q'],
                          W_pred_um=res.get('W_pred_um'), D_pred_um=res.get('D_pred_um'), errW_pct=res.get('W_error_pct'),
                          errD_pct=res.get('D_error_pct'), errProf_pct=res.get('contour_profile_error_pct'),
                          S=max(np.asarray(scores)/[5,5,10]) if scores is not None else None, over_6000K=peak>6000,
                          material_cap=peak>=7999.99 or 'above_table' in first or clamped,
                          cell_lookup_clamped=clamped, surface_over_8000K=ts is not None and ts>8000,
                          nonfinite_detected='nonfinite' in (first+' '+res.get('error','')).lower(), first_violation=first,
                          solver_call_seconds=tr.get('seconds'), error=res.get('error',''))
            if writer is None:
                writer = csv.DictWriter(cf, list(record))
                writer.writeheader()
            writer.writerow(record)
            cf.flush()

        for cid in CASES:
            row = targets[cid]
            archived = json.loads((ROOT/f'data-pure/cal_train47/cases/{cid}.json').read_text(encoding='utf-8'))['best']
            prm = {k:float(archived['params'][k]) for k in KEYS}
            lz = float(archived['result']['domain_lz_um'])
            p, v = float(row['P_W']), float(row['V_mm_s'])
            bounds = stage21.build_case_bounds_final(p, v, depth_kernel='taper_power', r_surface_um=28.9025)
            a2_lz = max(lz, stage21.choose_safe_lz_um(bounds['H_um'][1]))
            for arm, evaporation in [('baseline_on',evap_on), ('A1_off_fixed',None)]:
                ev.evaporation = evaporation
                summarize(row, arm, prm, prm, lz, evaluate(row, prm, lz, arm))
            arm = 'A2_off_refit'
            fit = opt.optimize_case_composite(lambda theta: evaluate(row, theta, a2_lz, arm), p, v,
                      target={k:float(row[k]) for k in ('W_um','D_um','p','q')}, bounds=bounds,
                      seed=1701, init_mode='parego8', n_budget=16, n_mc=32,
                      early_stop_score=0.70, early_stop_max_T_K=float('inf'))
            best = fit['best']
            summarize(row, arm, best['params'] if best else {}, prm, a2_lz,
                      best['result'] if best else {'status':'no_valid_candidate'})
            counts[cid] = {k:fit[k] for k in ('n_evaluations','n_success','n_failed','early_stopped','best_joint_score')}
            save(f'{cid}_optimizer.json', fit)

    save('run_metadata.json', dict(wall_s=time.perf_counter()-start, history=counts,
         numerics=ev.numerics, production=ev.production_profile, device=ev.wp.get_device('cuda:0').name))


if __name__ == '__main__':
    main()
