from __future__ import annotations
import csv, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOLVER_DIR = ROOT / 'Solver_runner' / 'Solver'
STAGE34_DIR = ROOT / 'stage34_clean73_full_rerun_patch'
for p in (str(SOLVER_DIR), str(STAGE34_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

CASE_ID = 'P200_V2600'
INPUT_CSV = ROOT / 'data-pure' / 'planB_temp_slices' / 'inputs' / 'planB_4cases_inputs.csv'
EVAL_CONFIG = ROOT / 'pure-final' / 'stage4_warp_interface' / 'evaluation_configuration.json'
GRID_UM, DT_US, SUBSTEPS = 5.0, 1.0, 8
LX_UM, LY_HALF_UM, LZ_UM = 1400.0, 200.0, 400.0
SCAN_UM, TARGET_FRAC = 1000.0, 0.80
R0_UM, T_SOLIDUS_K, T_LIQUIDUS_K = 28.9025, 1878.15, 1928.15


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    total_t0 = time.perf_counter()
    with INPUT_CSV.open('r', newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    matches = [r for r in rows if r['case_id'].strip() == CASE_ID]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one row for {CASE_ID}; found {len(matches)}')
    row = matches[0]
    if row['model'].strip() != 'M4v2_residual_e2e_physics_map':
        raise RuntimeError(f'Unexpected model: {row["model"]}')
    for k in ('P_W', 'V_mm_s', 'eta', 'chi', 'H_um', 'kappa_v', 'W_pred_um', 'D_pred_um'):
        row[k] = float(row[k])

    import warp as wp
    from production_materials import load_production_materials
    from warp_solver import WarpThermalSolver
    from finite_depth_dual_channel_source_final import FiniteDepthDualChannelSourceFinal

    material, evaporation, profile = load_production_materials()
    if not math.isclose(material.T_solidus, T_SOLIDUS_K, abs_tol=1e-9):
        raise RuntimeError(f'Solidus mismatch: {material.T_solidus}')
    if not math.isclose(material.T_liquidus, T_LIQUIDUS_K, abs_tol=1e-9):
        raise RuntimeError(f'Liquidus mismatch: {material.T_liquidus}')
    if profile.get('evaporation_branch') != 'janaf_nasa':
        raise RuntimeError(f'Unexpected evaporation branch: {profile.get("evaporation_branch")}')
    if not math.isclose(row['H_um'] + 160.0, LZ_UM, abs_tol=1e-9) and row['H_um'] + 160.0 > LZ_UM:
        raise RuntimeError('The selected H does not leave the required 160 um buffer')

    numerics = json.loads(EVAL_CONFIG.read_text(encoding='utf-8'))
    if (float(numerics['grid_um']) != GRID_UM or float(numerics['dt_us']) != DT_US
            or int(numerics['substeps']) != SUBSTEPS):
        raise RuntimeError(f'Frozen numerical configuration mismatch: {numerics}')
    start_x_um = float(numerics['start_x_um'])
    sections = tuple(float(x) for x in numerics['section_distances_um'])
    nx, ny, nz = (int(round(v / GRID_UM)) for v in (LX_UM, LY_HALF_UM, LZ_UM))
    shape = (nx, ny, nz)
    dx = dy = dz = GRID_UM * 1e-6
    if row['H_um'] + 160.0 > LZ_UM:
        raise RuntimeError('Unsafe depth domain for this case')

    source_config = {
        'predicted_at_this_case': {
            'eta': row['eta'], 'chi': row['chi'],
            'H_um': row['H_um'], 'kappa_v': row['kappa_v'],
        },
        'fixed_params': {
            'surface_radius_um': R0_UM, 'a_x_um': R0_UM,
            'depth_kernel': 'taper_power', 'kernel_param': 1.5,
        },
    }
    source = FiniteDepthDualChannelSourceFinal(row['P_W'], source_config, dx, dy, dz, *shape)
    solver = WarpThermalSolver(
        material=material, source=source, nx=nx, ny=ny, nz=nz,
        dx=dx, dy=dy, dz=dz, start_x_um=start_x_um,
        section_distances_um=sections, device='cuda:0', evaporation=evaporation,
    )
    scan_duration_s = SCAN_UM * 1e-6 / (row['V_mm_s'] * 1e-3)
    n_scan = max(1, int(math.ceil(scan_duration_s / (DT_US * 1e-6) - 1e-12)))
    history_stride = max(1, int(round(n_scan * TARGET_FRAC)))
    captured: dict[str, object] = {}

    def callback(t_s: float, frame: np.ndarray) -> None:
        frac = t_s / scan_duration_s
        if not captured and abs(frac - TARGET_FRAC) <= 0.025:
            captured['frac'] = float(frac)
            captured['time_s'] = float(t_s)
            captured['T_half_K'] = np.asarray(frame, dtype=np.float32).copy()

    print(f'Running {CASE_ID}: M4-v2, P={row["P_W"]:g} W, V={row["V_mm_s"]:g} mm/s, grid={GRID_UM:g} um', flush=True)
    sim_t0 = time.perf_counter()
    result = solver.run_simulation(
        speed_mm_s=row['V_mm_s'], scan_length_um=SCAN_UM,
        dt_us=DT_US, substeps=SUBSTEPS, cool_us=0.0,
        history_callback=callback, history_stride=history_stride,
        energy_diagnostics=False, temperature_diagnostics=True,
    )
    solver_call_s = time.perf_counter() - sim_t0
    if 'T_half_K' not in captured:
        raise RuntimeError(f'No 80% scan snapshot captured; observed {list(captured)}')
    T_half = captured['T_half_K']
    if T_half.shape != shape or not np.isfinite(T_half).all():
        raise RuntimeError(f'Invalid field: shape={T_half.shape}; expected {shape}')

    # Mirror the native cell-centred half-width field over the solver's symmetry plane.
    T_full = np.concatenate((T_half[:, ::-1, :], T_half), axis=1)
    x_um = (np.arange(nx, dtype=np.float64) + 0.5) * GRID_UM
    y_half_um = (np.arange(ny, dtype=np.float64) + 0.5) * GRID_UM
    y_full_um = np.concatenate((-y_half_um[::-1], y_half_um))
    z_um = (np.arange(nz, dtype=np.float64) + 0.5) * GRID_UM
    if T_full.shape != (nx, 2 * ny, nz) or y_full_um.size != T_full.shape[1]:
        raise RuntimeError('Mirrored full-domain shape/coordinates mismatch')

    npz_path = OUT / 'P200_V2600_M4v2_full_3D_temperature_field.npz'
    np.savez_compressed(
        npz_path,
        T_full_symmetric_K=T_full.astype(np.float32, copy=False),
        T_solver_half_K=T_half.astype(np.float32, copy=False),
        x_um=x_um, y_full_um=y_full_um, y_half_um=y_half_um, z_um=z_um,
        grid_shape_full_xyz=np.asarray([nx, 2 * ny, nz], dtype=np.int32),
        grid_shape_solver_half_xyz=np.asarray([nx, ny, nz], dtype=np.int32),
    )
    elapsed = time.perf_counter() - total_t0
    metadata = {
        'status': 'complete', 'case_id': CASE_ID,
        'model': row['model'], 'regime': row.get('regime'),
        'P_W': row['P_W'], 'V_mm_s': row['V_mm_s'],
        'parameters': {k: row[k] for k in ('eta', 'chi', 'H_um', 'kappa_v')},
        'prediction': {'W_pred_um': row['W_pred_um'], 'D_pred_um': row['D_pred_um']},
        'source_fixed': {'surface_radius_um': R0_UM, 'depth_kernel': 'taper_power', 'taper_power': 1.5},
        'snapshot_scan_fraction': captured['frac'], 'snapshot_time_s': captured['time_s'],
        'snapshot_x_laser_um': start_x_um + row['V_mm_s'] * 1000.0 * float(captured['time_s']),
        'snapshot_field_max_K': float(T_full.max()),
        'full_scan_max_cell_K': float(result['max_cell_T_K']),
        'full_scan_max_surface_K': float(result['max_surface_T_K']),
        'grid_um': GRID_UM, 'dt_us': DT_US, 'substeps': SUBSTEPS,
        'domain_um_full': [LX_UM, 2.0 * LY_HALF_UM, LZ_UM],
        'domain_um_solver_half': [LX_UM, LY_HALF_UM, LZ_UM],
        'grid_shape_full_xyz': [nx, 2 * ny, nz],
        'grid_shape_solver_half_xyz': [nx, ny, nz],
        'field_axes': ['x_scan', 'y_transverse', 'z_bottom_to_top'],
        'temperature_unit': 'K', 'full_y_construction': 'mirror native y-half field across the symmetry plane; cell-centred coordinates -197.5...-2.5 and +2.5...+197.5 um; no center-plane cell is duplicated',
        'snapshot_definition': 'transient 3D field captured near 80% of the 1000 um laser scan; no post-scan cooling and not asserted to be steady-state',
        'thermal_material_profile_id': profile['profile_id'],
        'thermal_card_sha256': profile['thermal_card_sha256'],
        'evaporation_card_sha256': profile['evaporation_card_sha256'],
        'evaporation_branch': profile['evaporation_branch'],
        'warp_version': getattr(wp, '__version__', 'unknown'),
        'gpu': str(wp.get_device('cuda:0')),
        'source_inputs_csv': str(INPUT_CSV), 'source_inputs_csv_sha256': sha256(INPUT_CSV),
        'npz_sha256': sha256(npz_path),
        'solve_time_s': solver_call_s, 'run_wall_time_s': elapsed,
    }
    (OUT / 'P200_V2600_M4v2_full_3D_temperature_field_metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps({'status':'complete','field':str(npz_path),'shape_full':T_full.shape,
        'shape_solver_half':T_half.shape,'snapshot_scan_fraction':metadata['snapshot_scan_fraction'],
        'snapshot_time_s':metadata['snapshot_time_s'],'solve_time_s':solver_call_s,
        'run_wall_time_s':elapsed,'snapshot_max_K':metadata['snapshot_field_max_K'],
        'full_scan_max_cell_K':metadata['full_scan_max_cell_K'],
        'full_scan_max_surface_K':metadata['full_scan_max_surface_K']},ensure_ascii=False,indent=2), flush=True)

if __name__ == '__main__':
    main()

