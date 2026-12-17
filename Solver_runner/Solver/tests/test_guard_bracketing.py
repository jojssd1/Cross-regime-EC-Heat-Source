"""Guard-band roots: existing law retained, false upper-bound rejection fixed."""
from pathlib import Path
from types import SimpleNamespace
import math
import sys
import numpy as np
import pytest
from scipy.optimize import brentq

SOLVER=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOLVER))
from production_materials import load_production_materials
from evaporation import TC4EvaporationCard,solve_surface_temperature

def fixture(kind):
    m,e,_=load_production_materials()
    if kind=='legacy':
        e=TC4EvaporationCard(SOLVER/'data/tc4_evaporation_extrapolated_6000K.json',branch='janaf_nasa')
    tc=300. if kind=='two_roots' else 6500.
    if kind=='legacy':tc=2800.
    dz=5e-6 if kind=='two_roots' else 10e-6
    g=2*float(m.k(tc))/dz
    qs=89902265240.68289
    target=7000. if kind!='legacy' else 3500.
    if kind in ('guard_root','legacy'):
        qs=g*(target-tc)+m.h_conv*(target-300.)+e.evaluate(target)['heat_flux_total_W_m2']
    if kind=='no_root':qs=1e12
    def residual(ts):
        return g*(tc-ts)+qs-m.h_conv*(ts-300.)-e.evaluate(ts,float(m.liquid_fraction(ts)))['heat_flux_total_W_m2']
    expected=None
    if kind=='two_roots':
        expected=brentq(residual,300.,6000.)
        assert brentq(residual,6000.,8000.)>6000.
        assert residual(8000.)>0. and residual(6000.)<0.
    elif kind!='no_root':expected=target
    return m,e,tc,dz,qs,expected

@pytest.mark.parametrize('kind',['two_roots','guard_root','no_root','legacy'])
def test_cpu_selects_stable_bracket_or_rejects_true_overflow(kind):
    m,e,tc,dz,qs,target=fixture(kind)
    args=(tc,float(m.k(tc)),dz,qs,0.,300.,m.h_conv,m.T_solidus,m.T_liquidus,e)
    if target is None:
        with pytest.raises(ValueError,match='exceeds'):solve_surface_temperature(*args)
    else:
        assert solve_surface_temperature(*args)==pytest.approx(target,abs=2e-6)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('kind',['two_roots','guard_root','no_root','legacy'])
def test_warp_surface_monitor_and_rhs_use_the_same_bracket(device,kind):
    wp=pytest.importorskip('warp')
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    from warp_solver import WarpThermalSolver,compute_rhs_kernel
    from solver_diagnostics import ThermalDiagnostics
    m,e,tc,dz,qs,target=fixture(kind)
    dx=dy=10e-6
    src=SimpleNamespace(surface_target_W=qs*dx*dy,volume_target_W=0.,moment_per_area_factor=0.,
         depth_weights=np.zeros(2,dtype=np.float32),evaluate_1d_profiles=lambda bx,by:tuple(np.ones(1,dtype=np.float32) for _ in range(4)))
    s=WarpThermalSolver(m,src,nx=1,ny=1,nz=2,dx=dx,dy=dy,dz=dz,section_distances_um=(),evaporation=e,device=device)
    s.T=wp.full(s.shape,tc,dtype=float,device=device)
    s.k_field=wp.full(s.shape,float(m.k(tc)),dtype=float,device=device)
    profiles=[wp.ones(1,dtype=float,device=device) for _ in range(4)]
    diag=ThermalDiagnostics(s,1e-9,1)
    diag.surface(profiles,0.,src.surface_target_W,0)
    surface=float(diag.surface_last.numpy()[0,0])
    rhs=wp.zeros(s.shape,dtype=float,device=device)
    wp.launch(compute_rhs_kernel,dim=s.shape,inputs=[s.T,s.k_field,profiles[2],profiles[3],s.depth_w_wp,profiles[0],profiles[1],
        0.,src.surface_target_W,0.,dx,dy,dz,300.,m.h_conv,*s.evap_kernel_args,s.evaporation_status,1,1,2,rhs],device=device)
    flagged=bool(np.any(s.evaporation_status.numpy()))
    if target is None:
        assert flagged and diag.has_error()
    else:
        assert not flagged and not diag.has_error()
        assert surface==pytest.approx(target,abs=.02)
        assert np.isfinite(rhs.numpy()).all()

def test_guard_heat_flux_and_legacy_policy_are_preserved():
    _,e,_=load_production_materials()
    assert e.surface_bracket_split_K==6000.
    assert e.evaluate(8000.)['heat_flux_total_W_m2']/e.evaluate(6000.)['heat_flux_total_W_m2']==pytest.approx(math.sqrt(.75),rel=1e-13)
    old=TC4EvaporationCard(SOLVER/'data/tc4_evaporation_extrapolated_6000K.json',branch='janaf_nasa')
    assert old.surface_bracket_split_K==old.temperature_range_K[1]==6000.

def test_guard_metadata_cannot_enable_unsupported_nonconstant_tail(tmp_path):
    import json
    p=SOLVER/'data/tc4_evaporation_extrapolated_8000K.json'
    card=json.loads(p.read_text(encoding='utf-8'))
    table=card['thermodynamics']['high_temperature_extension']['extended_diagnostic_tables']['Ti']
    nodes=table.get('Cp_integrated_nodes',table.get('nodes'))
    nodes[-1]['p_pure_Pa']*=1.01
    target=tmp_path/'changed.json';target.write_text(json.dumps(card))
    with pytest.raises(ValueError,match='constant pressure'):TC4EvaporationCard(target,branch='janaf_nasa')
