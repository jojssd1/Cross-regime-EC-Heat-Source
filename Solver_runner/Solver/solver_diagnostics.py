"""Non-mutating GPU temperature/validity instrumentation for Warp FVM.

First events are ordered by RK evaluation, then cell index, then error kind.
This identifies the first discrete detection, not a continuous crossing time.
"""
from __future__ import annotations
import math
import time
import numpy as np
import warp as wp
from warp_solver import _solve_surface_temperature, _surface_balance

NO_EVENT = np.iinfo(np.int64).max
KINDS = ('enthalpy_below_table','enthalpy_above_table','conductivity_temperature_below_table',
         'conductivity_temperature_above_table','nonfinite_cell_state','evaporation_balance_above_table',
         'nonfinite_surface_temperature','surface_reconstruction_above_evaporation_table')

class ThermalSimulationInvalid(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics

@wp.func
def record_event(events:wp.array(dtype=wp.int64),stage:int,flat:int,ncells:int,kind:int):
    key = (wp.int64(stage)*wp.int64(ncells)+wp.int64(flat))*wp.int64(8)+wp.int64(kind)
    wp.atomic_min(events,0,key)

@wp.kernel
def audit_cell_state(H:wp.array3d(dtype=float),T:wp.array3d(dtype=float),evap_status:wp.array2d(dtype=int),
                     h_min:float,h_max:float,k_min:float,k_max:float,ny:int,nz:int,ncells:int,
                     cell_stage:int,evap_stage:int,events:wp.array(dtype=wp.int64)):
    i,j,k=wp.tid()
    flat=(i*ny+j)*nz+k
    hv=H[i,j,k];tv=T[i,j,k]
    if not wp.isfinite(hv) or not wp.isfinite(tv):
        record_event(events,cell_stage,flat,ncells,4)
    else:
        if hv<h_min: record_event(events,cell_stage,flat,ncells,0)
        if hv>h_max: record_event(events,cell_stage,flat,ncells,1)
        if tv<k_min: record_event(events,cell_stage,flat,ncells,2)
        if tv>k_max: record_event(events,cell_stage,flat,ncells,3)
    if k==nz-1 and evap_status[i,j]!=0:
        record_event(events,evap_stage,flat,ncells,5)

@wp.kernel
def monitor_surface(T:wp.array3d(dtype=float),kfield:wp.array3d(dtype=float),
                    fx_s:wp.array(dtype=float),fy_s:wp.array(dtype=float),fx_v:wp.array(dtype=float),fy_v:wp.array(dtype=float),
                    pvol:float,psurf:float,moment:float,dx:float,dy:float,dz:float,tsub:float,hconv:float,
                    liquidus:float,solidus:float,evap_enabled:int,logp:wp.array2d(dtype=float),latent:wp.array2d(dtype=float),
                    mass:wp.array(dtype=float),fraction:wp.array(dtype=float),gamma:float,ae:float,ac:float,pback:float,
                    gas_r:float,evap_min:float,evap_max:float,evap_split:float,evap_invdt:float,evap_n:int,
                    ny:int,nz:int,ncells:int,stage:int,events:wp.array(dtype=wp.int64),
                    peak:wp.array(dtype=float),last_surface:wp.array2d(dtype=float)):
    i,j=wp.tid()
    tc=T[i,j,nz-1];kc=kfield[i,j,nz-1]
    qs=psurf*fx_s[i]*fy_s[j]/(dx*dy)
    cm=pvol*fx_v[i]*fy_v[j]*moment
    ts=float(0.)
    if evap_enabled!=0:
        ts=_solve_surface_temperature(tc,kc,dz,qs,cm,tsub,hconv,liquidus,solidus,evap_enabled,
             logp,latent,mass,fraction,gamma,ae,ac,pback,gas_r,evap_min,evap_max,evap_split,evap_invdt,evap_n)
        upper_residual=_surface_balance(evap_max,tc,kc/(.5*dz),qs,cm,tsub,hconv,
             liquidus,solidus,evap_enabled,logp,latent,mass,fraction,gamma,ae,ac,pback,gas_r,evap_min,evap_invdt,evap_n)
        if tsub<evap_split and evap_split<evap_max:
            split_residual=_surface_balance(evap_split,tc,kc/(.5*dz),qs,cm,tsub,hconv,
                 liquidus,solidus,evap_enabled,logp,latent,mass,fraction,gamma,ae,ac,pback,gas_r,evap_min,evap_invdt,evap_n)
            upper_residual=wp.min(upper_residual,split_residual)
        if upper_residual>0.:
            record_event(events,stage,(i*ny+j)*nz+nz-1,ncells,7)
    else:
        g=kc/(.5*dz)
        ts=(g*tc+hconv*tsub+qs+cm)/(g+hconv)
    if not wp.isfinite(ts):
        record_event(events,stage,(i*ny+j)*nz+nz-1,ncells,6)
    else:
        wp.atomic_max(peak,0,ts)
    last_surface[i,j]=ts

def table_coverage(solver):
    m=solver.material
    return {'enthalpy_temperature_K':[float(m.T_table[0]),float(m.T_table[-1])],
            'enthalpy_J_m3':[float(solver.H_min),float(solver.H_min+solver.N_H_minus_1/solver.inv_dH)],
            'conductivity_lookup_temperature_K':[float(solver.T_k_min),float(solver.T_k_min+solver.N_k_minus_1/solver.inv_dT_k)],
            'material_cp_nodes_K':[float(m.cp_knots[0]),float(m.cp_knots[-1])],
            'material_k_nodes_K':[float(m.k_knots[0]),float(m.k_knots[-1])],
            'evaporation_temperature_K':[float(solver.evap_T_min),float(solver.evap_T_max)] if solver.evaporation_enabled else None,
            'material_extrapolation':'Existing endpoint-hold law; ranges are reported, not silently extended.'}

class ThermalDiagnostics:
    def __init__(self,solver,dt_sub_s,substeps):
        self.s=solver;self.dt=dt_sub_s;self.substeps=substeps
        self.ncells=solver.nx*solver.ny*solver.nz
        self.first=wp.array(np.array([NO_EVENT],dtype=np.int64),dtype=wp.int64,device=solver.device)
        self.surface_peak=wp.full(1,solver.material.T_sub,dtype=float,device=solver.device)
        self.surface_last=wp.full((solver.nx,solver.ny),solver.material.T_sub,dtype=float,device=solver.device)
    def audit(self,H,T,global_substep,predictor):
        s=self.s;base=4*global_substep
        wp.launch(audit_cell_state,dim=s.shape,inputs=[H,T,s.evaporation_status,
            s.H_min,s.H_min+s.N_H_minus_1/s.inv_dH,s.T_k_min,s.T_k_min+s.N_k_minus_1/s.inv_dT_k,
            s.ny,s.nz,self.ncells,base+(1 if predictor else 3),base+(0 if predictor else 2),self.first],device=s.device)
    def surface(self,profiles,pvol,psurf,global_substep):
        s=self.s
        wp.launch(monitor_surface,dim=(s.nx,s.ny),inputs=[s.T,s.k_field,*profiles,pvol,psurf,s.source.moment_per_area_factor,
            s.dx,s.dy,s.dz,s.material.T_sub,s.material.h_conv,*s.evap_kernel_args,
            s.ny,s.nz,self.ncells,4*global_substep+3,self.first,self.surface_peak,self.surface_last],device=s.device)
    def has_error(self): return int(self.first.numpy()[0])!=NO_EVENT
    def report(self):
        s=self.s;key=int(self.first.numpy()[0]);first=None
        if key!=NO_EVENT:
            event,kind=divmod(key,8);stage,flat=divmod(event,self.ncells)
            i,remainder=divmod(flat,s.ny*s.nz);j,k=divmod(remainder,s.nz)
            sub,phase=divmod(stage,4)
            first={'kind':KINDS[kind],'rk_evaluation':['rhs_current','predictor','rhs_predictor','corrector_or_surface_monitor'][phase],
                'global_substep_1based':sub+1,'macro_step_1based':sub//self.substeps+1,
                'evaluation_time_s':(sub+(0 if phase==0 else 1))*self.dt,
                'cell_index_0based':[i,j,k],'cell_center_xyz_um':[(i+.5)*s.dx*1e6,(j+.5)*s.dy*1e6,(k+.5)*s.dz*1e6],
                'depth_below_top_um':(s.nz-k-.5)*s.dz*1e6,
                'ordering':'Earliest discrete RK evaluation; ties resolve by lowest cell index then category. Not an exact continuous crossing time.'}
        return {'numerically_valid':first is None,'first_violation':first,'table_coverage':table_coverage(s),
                'max_surface_T_K':float(self.surface_peak.numpy()[0]),
                'surface_peak_scope':'All top faces sampled at completed macro steps, using the same boundary reconstruction as the solver.',
                'physical_temperature_validation_established':False,'clamped_fields_usable':False if first is not None else None}

def evaluate_candidate(solve,objectives=None):
    """Feasibility gate: never call objective code for a rejected thermal run."""
    t=time.perf_counter()
    try:
        out=solve()
    except ThermalSimulationInvalid as exc:
        return {'feasible':False,'objectives':None,'error':str(exc),'diagnostics':exc.diagnostics,'call_wall_s':time.perf_counter()-t}
    if not out.get('validity',{}).get('numerically_valid',False):
        return {'feasible':False,'objectives':None,'error':'Missing or failed thermal validity contract.','call_wall_s':time.perf_counter()-t}
    values=objectives(out) if objectives is not None else None
    if values is not None and not np.all(np.isfinite(np.asarray(values,dtype=float))):
        return {'feasible':False,'objectives':None,'error':'Nonfinite objective values.','call_wall_s':time.perf_counter()-t}
    return {'feasible':True,'objectives':values,'result':out,'call_wall_s':time.perf_counter()-t}
