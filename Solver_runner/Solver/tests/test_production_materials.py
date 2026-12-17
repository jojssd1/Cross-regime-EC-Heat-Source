"""Production selection and real CPU/CUDA lookup tests for the 8000 K card."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import pytest

SOLVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOLVER))
from materials import TC4Material
from production_materials import load_production_materials, production_profile


def test_selected_cards_reach8000_and_preserve_original_region():
    material, evaporation, profile = load_production_materials()
    project = SOLVER.parents[1]
    ref = json.loads((project / "pure-final/stage2_presolver_preprocessing/reference/material_reference.json").read_text(encoding="utf-8-sig"))
    old = TC4Material(ref["material_card"])
    assert material.T_table[-1] == 8000.
    assert old.T_table[-1] == 5000.
    assert evaporation.temperature_range_K == (1800., 8000.)
    t = np.linspace(293.15, 4500., 20001)
    for fn in ("k", "cp", "H_from_T"):
        np.testing.assert_array_equal(getattr(material, fn)(t), getattr(old, fn)(t))
    assert np.all(np.diff(material.H_table) > 0.)
    np.testing.assert_allclose(material.T_from_H(material.H_from_T([5000., 6500., 7900., 8000.])),
                               [5000., 6500., 7900., 8000.], atol=1e-8)
    assert profile["card_values_modified"] is False


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_lookup_7900_is_not_clamped_and_above8000_is_flagged(device):
    wp = pytest.importorskip("warp")
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from warp_solver import WarpThermalSolver, update_H_and_T_kernel
    material, evaporation, _ = load_production_materials()
    source = SimpleNamespace(
        surface_target_W=0., volume_target_W=0., moment_per_area_factor=0.,
        depth_weights=np.zeros(2, dtype=np.float32),
        evaluate_1d_profiles=lambda bx, by: tuple(np.ones(1, dtype=np.float32) for _ in range(4)),
    )
    solver = WarpThermalSolver(material, source, nx=1, ny=1, nz=2,
                               dx=10e-6, dy=10e-6, dz=10e-6,
                               section_distances_um=(), evaporation=evaporation, device=device)
    assert solver.T_k_min + solver.N_k_minus_1 / solver.inv_dT_k == 8000.
    assert solver.evap_T_max == 8000.
    shape = (1, 1, 2)
    enthalpy = np.array([material.H_from_T(7900.), material.H_table[-1] + 1e8], dtype=np.float32).reshape(shape)
    H = wp.array(enthalpy, dtype=float, device=device)
    rhs = wp.zeros(shape, dtype=float, device=device)
    Hnew = wp.zeros(shape, dtype=float, device=device)
    Tnew = wp.zeros(shape, dtype=float, device=device)
    knew = wp.zeros(shape, dtype=float, device=device)
    status = wp.zeros(1, dtype=int, device=device)
    wp.launch(update_H_and_T_kernel, dim=shape, inputs=[
        H, rhs, 0., solver.H_min, solver.inv_dH, solver.T_table_wp, solver.N_H_minus_1,
        solver.T_k_min, solver.inv_dT_k, solver.k_table_wp, solver.N_k_minus_1,
        Hnew, Tnew, knew, status,
    ], device=device)
    result = Tnew.numpy().ravel()
    assert result[0] == pytest.approx(7900., abs=.005)
    assert result[1] == pytest.approx(8000., abs=.005)
    assert knew.numpy().ravel()[0] == pytest.approx(material.k(7900.), rel=1e-6)
    assert int(status.numpy()[0]) > 0


def test_cli_defaults_select_the_production_pair(monkeypatch):
    import solver_runner
    active = production_profile()
    monkeypatch.setattr(sys, "argv", ["solver_runner.py", "--structured-source-config", "unused.json",
                                    "--power", "200", "--speed", "1700", "--evaporation"])
    args = solver_runner.parse_args()
    assert Path(args.material_card) == Path(active["thermal_card_path"])
    assert Path(args.evaporation_card) == Path(active["evaporation_card_path"])
    assert args.evaporation_branch == "janaf_nasa"
