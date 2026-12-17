"""Run --pilot first, then run without arguments. Reuse matching completed trials."""
import argparse, csv, json, sys, time, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/'results'
DATA = ROOT/'data-pure'
sys.path.insert(0,str(ROOT/'pure-final/stage20_composite_bo/v2_composite_bo_patch'))
import run_composite_calibration as stage21
from composite_forward_optimizer import extract_forward_observables

KEYS = ['eta','chi','H_um','kappa_v']
W = np.array([20.,20.,10.,10.,10.,10.])
PILOT = ['P50_V1700','P150_V2000','P300_V2300']
REQUIRED = PILOT + ['P500_V2900','P200_V800']

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def dump(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

def select():
    pool={}
    for file,folder,n in [('inner_train_47','cal_train47',47),('inner_validation_12','cal_val12',12)]:
        rows=read(DATA/'splits'/(file+'.csv'))
        assert len(rows)==n
        for x in rows:
            cid=x['case_id']; assert cid not in pool
            t={k:float(x[k]) for k in ('P_W','V_mm_s','W_um','D_um','p','q')}
            assert cid=='P%d_V%d'%(t['P_W'],t['V_mm_s'])
            dw=t['D_um']/t['W_um']
            pool[cid]=dict(case_id=cid,folder=folder,split=x['split'],target=t,D_over_W=dw,
                regime='conduction' if dw<.5 else 'transition' if dw<=1 else 'outside_transition_window')
    excluded=[x for x in pool.values() if x['D_over_W']>1]
    assert [x['case_id'] for x in excluded]==['P250_V1100']
    selected=[]
    for reg,n in [('conduction',8),('transition',12)]:
        g=sorted((x for x in pool.values() if x['regime']==reg),key=lambda x:x['D_over_W'])
        # Assign mandatory tracks to nearest free empirical quantile slots.
        slots=list(np.linspace(0,len(g)-1,n)); used=set()
        for j,x in enumerate(g):
            if x['case_id'] in REQUIRED:
                slots.remove(min(slots,key=lambda s:abs(s-j))); used.add(j)
        for s in slots:
            used.add(min(sorted(set(range(len(g)))-used),key=lambda j:abs(j-s)))
        selected.extend(g[j] for j in sorted(used))
    assert len(selected)==20 and set(REQUIRED)<={x['case_id'] for x in selected}
    span=lambda a:[min(x['D_over_W'] for x in a),max(x['D_over_W'] for x in a)]
    return selected,dict(selected=selected,excluded=excluded,development_range=span(pool.values()),
        eligible_range=span([x for x in pool.values() if x['D_over_W']<=1]),sample_range=span(selected),
        weights=W.tolist(),parameters=KEYS,observations=['W/Wexp','D/Dexp','r25','r50','r75','r90'])

def run(ev,case,mode,point,params,lz,tag):
    saved=ev.evaporation; start=time.perf_counter(); audit=tag=='base'
    row=dict(case_id=case['case_id'],**case['target'])
    q=dict(case_id=row['case_id'],evap_mode=mode,expand_point=point,tag=tag,params=params,
           domain_lz_um=lz,energy_diagnostics=audit,status='failed')
    try:
        ev.evaporation=saved if mode=='ON' else None
        a=ev.evaluate(row,params,domain_lz_um=lz,energy_diagnostics=audit)
        q.update(solver_s=a.get('solver_call_seconds'),reason=a.get('error',''))
        if a['status']!='complete':return q
        b=extract_forward_observables(a)
        y=[b['W']/row['W_um'],b['D']/row['D_um']]+[float(np.clip(b['w'+k]/b['W'],0,1.15)) for k in ('25','50','75','90')]
        if not np.isfinite(y+list(b.values())).all():
            q['reason']='nonfinite';return q
        q.update(observables=b,y=y,section_um=a['best_section_um'],L1_pct=a['contour_profile_error_pct'])
        if audit:
            ed=a['energy_diagnostics']; terms=ed['terms_J']; frac=terms['evaporation_loss']/(terms['surface_input']+terms['volume_input'])
            assert math.isfinite(frac) and (mode=='ON' or frac==0)
            q.update(energy=ed,f_evap_abs=frac)
        q['status']='complete' if max(b['T_s'],b['T_c'])<8000 else 'temperature_limit'
        if q['status']!='complete':q['reason']='peak at or above 8000 K'
    except Exception as exc:
        q['reason']=repr(exc)
    finally:
        ev.evaporation=saved
        q['wall_s']=time.perf_counter()-start
    return q

def batch(pilot):
    start=time.perf_counter(); OUT.mkdir(exist_ok=True)
    ev=stage21.WarpEvaluatorFinal(ROOT)
    assert tuple(ev.numerics[k] for k in ('grid_um','dt_us','substeps'))==(5,1,8)
    assert ev.production_profile['enthalpy_temperature_range_K'][-1]==8000 and ev.evaporation is not None
    selected,meta=select(); meta.update(numerics=ev.numerics,material=ev.production_profile,audit='base only')
    dump(OUT/'metadata.json',meta)
    cases={x['case_id']:x for x in selected}
    refits={x['case_id']:x for x in read(ROOT/'evap_ablation_5tracks/evap_ablation_summary.csv') if x['arm']=='A2_off_refit'}
    path=OUT/'local_jacobian_raw_trials.jsonl'; cache={}
    def key(x):return tuple(x[k] for k in ('case_id','evap_mode','expand_point','tag'))
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            x=json.loads(line); assert key(x) not in cache; cache[key(x)]=x
    todo=[(cid,'ON','baseline_on') for cid in PILOT]
    if not pilot:
        todo.extend((cid,'ON','baseline_on') for cid in cases if cid not in PILOT)
        todo.extend((cid,'OFF',pt) for cid in PILOT for pt in ('baseline_on','A2_off_refit'))
    with path.open('a',encoding='utf-8') as f:
        for cid,mode,pt in todo:
            case=cases[cid]; best=json.loads((DATA/case['folder']/'cases'/(cid+'.json')).read_text(encoding='utf-8-sig'))['best']
            a=best['result']; src=best['params'] if pt=='baseline_on' else refits[cid]
            lz=float(a['domain_lz_um']); p={k:float(src[k]) for k in KEYS}
            steps=[max(.01,.02*p['eta']),.015,.03*p['H_um'],.03*p['kappa_v']]
            jobs={'base':p}
            for k,h in zip(KEYS,steps):
                for sign in (-1,1):
                    v=p[k]+sign*h
                    if k=='chi' and not .05<=v<=.95:continue
                    jobs[k+('+' if sign==1 else '-')]=dict(p,**{k:v})
            for tag,par in jobs.items():
                idx=(cid,mode,pt,tag)
                if idx not in cache:
                    q=run(ev,case,mode,pt,par,lz,tag)
                    f.write(json.dumps(q,allow_nan=False)+'\n');f.flush();cache[idx]=q
                q=cache[idx]; assert q['params']==par and q['domain_lz_um']==lz
                if tag=='base' and mode=='ON':
                    ref=[a['W_pred_um']/case['target']['W_um'],a['D_pred_um']/case['target']['D_um']]+[a['r'+s+'_sim'] for s in ('25','50','75','90')]
                    assert q['status']=='complete' and np.allclose(q['y'],ref,atol=1e-6,rtol=1e-6), (cid,q.get('reason'),q.get('y'),ref)
                    print(cid,'y',np.round(q['y'],5),'evap',round(q['f_evap_abs'],5),flush=True)
            print(cid,mode,pt,len(cache),round(time.perf_counter()-start,2),flush=True)
    dump(OUT/('pilot_time.json' if pilot else 'full_time.json'),dict(wall_s=time.perf_counter()-start))

def ratio(a,b):
    return float(a/b) if abs(b)>1e-12 else None

def analyze(case,group):
    base=group['base']; p=base['params']; scale=np.array([p['eta'],1.,p['H_um'],p['kappa_v']])
    failed=[k for k,v in group.items() if k!='base' and v['status']!='complete']
    row={k:case[k] for k in ('case_id','regime','D_over_W','split')}
    row.update(evap_mode=base['evap_mode'],expand_point=base['expand_point'],**p,
               domain_lz_um=base['domain_lz_um'],base_status=base['status'],f_evap_abs=base.get('f_evap_abs'),
               n_failed_perturb=len(failed),failed_tags='|'.join(failed),n_trials=len(group),
               status='invalid_base' if base['status']!='complete' else 'incomplete')
    J=np.full((6,4),np.nan)
    for j,k in enumerate(KEYS):
        lo=group.get(k+'-'); hi=group.get(k+'+'); method='central'
        if k=='chi' and (lo is None or hi is None):
            method='forward' if lo is None else 'backward'
            lo=lo or base;hi=hi or base
        if lo is None or hi is None or any(s['status']!='complete' for s in (base,lo,hi)):
            method='invalid'
        else:
            J[:,j]=(np.array(hi['y'])-lo['y'])/(hi['params'][k]-lo['params'][k])
        row['fd_'+k]=method
    A=J*W[:,None]; B=A*scale
    def matrix(M):return [[float(z) if np.isfinite(z) else None for z in line] for line in M]
    detail=dict(J=matrix(J),J_w=matrix(A),J_scaled=matrix(B),scale=scale.tolist())
    def slope_values(s,dim):
        row['s_'+dim]=s
        row['c_local_'+dim]=ratio(s,p['eta']+p['chi']*s) if s is not None else None
    if np.isfinite(A[:,:2]).all():
        a,b=A[:,0],A[:,1]; s=ratio(-a@b,a@a); slope_values(s,'2D')
        if s is not None:
            row['residual_ratio_2D']=ratio(np.linalg.norm(b+s*a),np.linalg.norm(b))
            assert np.isclose(a@(b+s*a),0,atol=1e-8)
    if np.isfinite(B).all():
        U,sig,Vt=np.linalg.svd(B,full_matrices=False)
        assert np.allclose((U*sig)@Vt,B)
        v=Vt[-1].copy()
        if v[1]<0:v=-v
        phys=scale*v
        detail.update(v4=v.tolist(),physical_direction=phys.tolist(),singular_values=sig.tolist())
        for j,k in enumerate(['eta','chi','H','kv']):
            row['sigma'+str(j+1)]=float(sig[j]);row['v4_'+k]=float(v[j]);row['share_'+k]=float(v[j]**2)
        row['cond_num']=ratio(sig[0],sig[-1]);row['rank']=int(np.linalg.matrix_rank(B))
        slope_values(ratio(phys[0],phys[1]),'4D');row['status']='complete'
        assert np.isclose(np.linalg.norm(B@v),sig[-1])
    return row,detail

def report(pilot):
    import collections
    meta=json.loads((OUT/'metadata.json').read_text())
    cases={x['case_id']:x for x in meta['selected']}
    groups=collections.defaultdict(dict)
    for line in (OUT/'local_jacobian_raw_trials.jsonl').read_text().splitlines():
        x=json.loads(line); idx=x['case_id'],x['evap_mode'],x['expand_point']
        if pilot and (idx[0] not in PILOT or idx[1]!='ON'):continue
        assert x['tag'] not in groups[idx] and x['energy_diagnostics']==(x['tag']=='base')
        groups[idx][x['tag']]=x
    assert len(groups)==(3 if pilot else 26)
    rows=[]; matrices={}; stats=[]
    directory=OUT/'pilot' if pilot else OUT;directory.mkdir(exist_ok=True)
    for idx,g in groups.items():
        row,detail=analyze(cases[idx[0]],g);rows.append(row);matrices['/'.join(idx)]=detail
        if pilot or idx[1]=='OFF':print(*idx,row['status'],row.get('c_local_2D'),row.get('c_local_4D'))
    def write(name,values):
        with (directory/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(dict.fromkeys(k for v in values for k in v)));w.writeheader();w.writerows(values)
    write('local_jacobian_summary.csv',rows);dump(directory/'matrices.json',matrices)
    for label in ['conduction','transition','ON_paired','OFF_fixed','OFF_refit']:
        if label in ('conduction','transition'):
            subset=[x for x in rows if x['regime']==label and x['evap_mode']=='ON']
        else:
            subset=[x for x in rows if x['case_id'] in PILOT and x['evap_mode']==label.split('_')[0]
                    and (x['expand_point']=='A2_off_refit')==(label=='OFF_refit')]
        if not subset:continue
        for metric in ['c_local_2D','c_local_4D','s_2D','s_4D','residual_ratio_2D','cond_num','f_evap_abs']:
            vals=[x[metric] for x in subset if x.get(metric) is not None]
            q=np.percentile(vals,[25,50,75]).tolist() if vals else [None]*3
            stats.append(dict(group=label,metric=metric,total=len(subset),valid=len(vals),Q1=q[0],median=q[1],Q3=q[2],IQR=q[2]-q[0] if vals else None))
            if metric.startswith('c_local'):print(label,metric,len(vals),'Q1/median/Q3',q)
    write('group_stats.csv',stats)
    trials=[q for g in groups.values() for q in g.values()]
    summary=dict(n_trials=len(trials),trial_status=dict(collections.Counter(q['status'] for q in trials)),
                 solver_seconds=sum(q.get('solver_s') or 0 for q in trials),
                 trial_wall_seconds=sum(q['wall_s'] for q in trials),group_stats=stats,
                 scale='eta,1,H_um,kappa_v at each expansion point; shares are squared v4 components',
                 validity='Exclude >=8000 K peak, table failures and nonfinite observations. No substitution for failed differences.')
    dump(directory/'report.json',summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--report-only',action='store_true');args=parser.parse_args()
    if not args.report_only:batch(args.pilot)
    report(args.pilot)
