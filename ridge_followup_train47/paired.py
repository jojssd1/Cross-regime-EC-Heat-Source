"""Summarize paired simulated geometry responses. Standard library only."""
import csv,sys,statistics,math
from pathlib import Path
R=Path(__file__).resolve().parent
if len(sys.argv)<3:raise SystemExit('python paired.py new_output_folder first_results.csv [other_results.csv ...]')
def read(path):
 with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
 if not rows:return
 with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
inputs={q['run_id']:q for f in ['01_train_235.csv','02_halfstep_188.csv','03_val_60.csv'] for q in read(R/f)}
supplied=[r for path in sys.argv[2:] for r in read(path)];byid={r['run_id']:r for r in supplied}
if len(byid)!=len(supplied) or not byid or not set(byid)<=set(inputs):raise ValueError('Check IDs, duplicates or unexpected files')
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
sets={(inputs[j]['subset'],inputs[j]['step']) for j in byid if inputs[j]['step']!='base'}
if not sets:raise ValueError('No comparison rows found')
results=[];stats=[]
for sub,step in sorted(sets):
 for c in [q for q in inputs.values() if q['subset']==sub and q['step']=='base']:
  case=c['case_id']; qlist=[q for q in inputs.values() if q['step']==step and q['case_id']==case];assert len(qlist)==4
  rows=[c]+qlist;measures={};flag=[]
  for q in rows:
   key=q['run_id']; r=byid.get(key)
   if not r or r['status'].strip().lower()!='complete':flag.append(key);continue
   w=float(r['W_sim_um']);d=float(r['D_sim_um']);l=float(r['eL1_frac']);assert w>0 and d>0 and l>=0 and all(map(math.isfinite,[w,d,l]))
   v=[abs(w/float(c['W_exp_um'])-1)/.05,abs(d/float(c['D_exp_um'])-1)/.05,l/.10]
   measures[q['path'],q['sign']]=(max(v)+.15*sum(v),w,d,l)
  row=dict(subset=sub,step=step,case_id=case,regime='conduction' if float(c['D_over_W'])<.5 else 'transition',boundary='one_sided' if float(c['chi0'])==.05 else 'symmetric',check_DW_gt1=int(c['check_DW_gt1']),status='incomplete' if flag else 'complete',failed_or_missing='|'.join(flag),S0='',S_fix_eta='',S_fix_eff='',gain_S='',gain_L1_pctpoints='')
  if not flag:
   a,b=[[v for (path,sign),v in measures.items() if path==tag] for tag in ['fixed_eta','fixed_eta_eff']];assert len(a)==len(b)==2
   avg=lambda t,i:statistics.mean(s[i] for s in t)
   row.update(S0=measures['center','0'][0],S_fix_eta=avg(a,0),S_fix_eff=avg(b,0),gain_S=avg(a,0)-avg(b,0),gain_L1_pctpoints=100*(avg(a,3)-avg(b,3)))
  results.append(row)
 for reg in ['all','conduction','transition']:
  for keep in ['all','DW_le_1']:
   z=[r for r in results if r['subset']==sub and r['step']==step and (reg=='all' or r['regime']==reg) and (keep=='all' or not r['check_DW_gt1']) and r['boundary']=='symmetric'];valid=[r for r in z if r['status']=='complete'];g=[r['gain_S'] for r in valid];stats.append(dict(subset=sub,step=step,sample=keep,regime=reg,n_eligible=len(z),n_complete=len(valid),n_positive=sum(t>0 for t in g),median_gain_S=statistics.median(g) if g else '',median_gain_L1_pctpoints=statistics.median(r['gain_L1_pctpoints'] for r in valid) if g else ''))
write('track_pairs.csv',results);write('summary.csv',stats)
print(len(results),'case/step rows, incomplete:',sum(r['status']!='complete' for r in results))
