import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
wp=pytest.importorskip('warp')
from solver_diagnostics import ThermalDiagnostics,ThermalSimulationInvalid,evaluate_candidate

def fixture_solver():
    m=SimpleNamespace(T_sub=300.,T_table=np.array([250.,5000.]),cp_knots=np.array([293.,4500.]),k_knots=np.array([293.,4500.]))
    return SimpleNamespace(nx=2,ny=2,nz=3,shape=(2,2,3),device='cpu',material=m,
        dx=10e-6,dy=10e-6,dz=10e-6,H_min=0.,N_H_minus_1=100,inv_dH=1.,
        T_k_min=250.,N_k_minus_1=4500,inv_dT_k=1.,evaporation_enabled=1,evap_T_min=1800.,evap_T_max=6000.,
        evaporation_status=wp.zeros((2,2),dtype=int,device='cpu'))

def test_first_discrete_event_location_and_phase_are_stable():
    s=fixture_solver();d=ThermalDiagnostics(s,.5e-6,2)
    h=np.full(s.shape,50.,dtype=np.float32);t=np.full(s.shape,300.,dtype=np.float32)
    h[1,0,1]=120.;h[1,1,2]=150.
    d.audit(wp.array(h,dtype=float,device='cpu'),wp.array(t,dtype=float,device='cpu'),3,True)
    h[0,0,0]=200.
    d.audit(wp.array(h,dtype=float,device='cpu'),wp.array(t,dtype=float,device='cpu'),4,False)
    result=d.report();event=result['first_violation']
    assert not result['numerically_valid']
    assert event['kind']=='enthalpy_above_table'
    assert event['cell_index_0based']==[1,0,1]
    assert event['rk_evaluation']=='predictor'
    assert event['evaluation_time_s']==pytest.approx(2e-6)
    assert event['depth_below_top_um']==pytest.approx(15.)

def test_nonfinite_state_is_never_accepted():
    s=fixture_solver();d=ThermalDiagnostics(s,.5e-6,2)
    h=np.full(s.shape,50.,dtype=np.float32);t=np.full(s.shape,300.,dtype=np.float32);t[0,1,2]=np.nan
    d.audit(wp.array(h,dtype=float,device='cpu'),wp.array(t,dtype=float,device='cpu'),0,False)
    assert d.report()['first_violation']['kind']=='nonfinite_cell_state'

def test_evaporation_violation_is_timed_to_rhs_evaluation():
    s=fixture_solver();d=ThermalDiagnostics(s,.5e-6,2)
    status=np.zeros((2,2),dtype=np.int32);status[1,1]=1;s.evaporation_status=wp.array(status,dtype=int,device='cpu')
    h=wp.full(s.shape,50.,dtype=float,device='cpu');t=wp.full(s.shape,300.,dtype=float,device='cpu')
    d.audit(h,t,2,True);event=d.report()['first_violation']
    assert event['kind']=='evaporation_balance_above_table'
    assert event['rk_evaluation']=='rhs_current'
    assert event['evaluation_time_s']==pytest.approx(1e-6)
    assert event['cell_index_0based']==[1,1,2]

def test_objective_is_not_called_on_invalid_candidate():
    calls=[]
    def invalid():raise ThermalSimulationInvalid('overflow',{'numerically_valid':False})
    out=evaluate_candidate(invalid,lambda result:calls.append(result))
    assert not out['feasible'] and out['objectives'] is None and not calls

def test_unchecked_result_cannot_reach_objective():
    calls=[]
    out=evaluate_candidate(lambda:{'max_T_K':4000.},lambda result:calls.append(result))
    assert not out['feasible'] and not calls

def test_valid_candidate_and_nonfinite_objectives():
    solve=lambda:{'validity':{'numerically_valid':True},'x':2.}
    assert evaluate_candidate(solve,lambda r:[r['x']])['objectives']==[2.]
    out=evaluate_candidate(solve,lambda r:[float('nan')])
    assert not out['feasible'] and out['objectives'] is None

def test_real_solver_reports_distinct_surface_and_cell_temperatures(tmp_path):
    import json
    from materials import TC4Material
    from warp_solver import WarpThermalSolver
    card={'temperature_unit':'K','parameters':{'rho_solid':4405.,'T_solidus':1878.15,'T_liquidus':1928.15,'latent_heat':286000.,'h_conv':0.},
          'tables':{'cp':{'T':[250.,5000.],'v':[830.,830.]},'k_xy':{'T':[250.,5000.],'v':[30.,30.]},'k_z':{'T':[250.,5000.],'v':[30.,30.]}}}
    path=tmp_path/'constant.json';path.write_text(json.dumps(card))
    m=TC4Material(path,with_latent=False)
    src=SimpleNamespace(surface_target_W=1e8*(40e-6)**2,volume_target_W=0.,moment_per_area_factor=0.,depth_weights=np.zeros(4),
        evaluate_1d_profiles=lambda bx,by:tuple(np.ones(1,dtype=np.float32) for _ in range(4)))
    solver=WarpThermalSolver(m,src,nx=1,ny=1,nz=4,dx=40e-6,dy=40e-6,dz=10e-6,section_distances_um=(),device='cpu')
    result=solver.run_simulation(speed_mm_s=1000.,scan_length_um=1.,dt_us=1.,substeps=2)
    assert result['max_T_K']==result['max_cell_T_K']
    assert result['max_surface_T_K']>result['max_cell_T_K']
    assert result['max_section_surface_T_K'] is None
    assert result['validity']['table_coverage']['conductivity_lookup_temperature_K']==[250.,5000.]
    assert result['validity']['numerically_valid']
    src.surface_target_W=1e14*(40e-6)**2
    bad=WarpThermalSolver(m,src,nx=1,ny=1,nz=4,dx=40e-6,dy=40e-6,dz=10e-6,section_distances_um=(),device='cpu')
    with pytest.raises(ThermalSimulationInvalid) as info:
        bad.run_simulation(speed_mm_s=1000.,scan_length_um=2.,fail_fast_every_steps=1)
    assert info.value.diagnostics['first_violation']['kind']=='enthalpy_above_table'
    assert not info.value.diagnostics['numerically_valid']
