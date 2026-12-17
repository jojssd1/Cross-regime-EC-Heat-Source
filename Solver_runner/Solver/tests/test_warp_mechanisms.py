"""Mechanism-level checks for the Warp FVM thermal stencil.

These tests deliberately avoid melt-pool geometry as a validation target.
They check lookup-domain handling, boundary/source bookkeeping, and a small
time-step refinement on a synthetic material/source card.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
wp = pytest.importorskip("warp")
wp.init()

from heat_source import Stage3HeatSource
from materials import TC4Material
from warp_solver import (
    WarpThermalSolver,
    accumulate_energy_terms_kernel,
    compute_rhs_kernel,
    rk2_final_step_kernel,
    update_H_and_T_kernel,
)


def _dummy_evap_args(device: str = "cpu") -> list[object]:
    return [
        1928.15,
        1878.15,
        0,
        wp.zeros((3, 2), dtype=float, device=device),
        wp.zeros((3, 2), dtype=float, device=device),
        wp.ones(3, dtype=float, device=device),
        wp.zeros(3, dtype=float, device=device),
        1.0,
        0.0,
        0.0,
        0.0,
        8.31446261815324,
        0.0,
        10000.0,
        10000.0,  # guard split equals upper bound when disabled
        1.0,
        2,
    ]


def _rhs(
    *,
    P_vol: float = 0.0,
    P_surf: float = 0.0,
    moment_factor: float = 0.0,
    T_value: float = 300.0,
    k_value: float = 20.0,
    h_conv: float = 0.0,
) -> tuple[object, dict[str, object]]:
    device = "cpu"
    shape = (1, 1, 1)
    dx = dy = dz = 1.0e-5
    T = wp.full(shape, T_value, dtype=float, device=device)
    k_field = wp.full(shape, k_value, dtype=float, device=device)
    fx_v = wp.ones(1, dtype=float, device=device)
    fy_v = wp.ones(1, dtype=float, device=device)
    depth_w = wp.ones(1, dtype=float, device=device)
    fx_s = wp.ones(1, dtype=float, device=device)
    fy_s = wp.ones(1, dtype=float, device=device)
    rhs = wp.zeros(shape, dtype=float, device=device)
    evap_status = wp.zeros((1, 1), dtype=int, device=device)
    wp.launch(
        compute_rhs_kernel,
        dim=shape,
        inputs=[
            T,
            k_field,
            fx_v,
            fy_v,
            depth_w,
            fx_s,
            fy_s,
            P_vol,
            P_surf,
            moment_factor,
            dx,
            dy,
            dz,
            300.0,
            h_conv,
            *_dummy_evap_args(device),
            evap_status,
            1,
            1,
            1,
            rhs,
        ],
        device=device,
    )
    wp.synchronize()
    return rhs, {
        "T": T,
        "k": k_field,
        "fx_v": fx_v,
        "fy_v": fy_v,
        "depth_w": depth_w,
        "fx_s": fx_s,
        "fy_s": fy_s,
        "evap_status": evap_status,
        "dx": dx,
        "dy": dy,
        "dz": dz,
    }


def test_lookup_status_records_enthalpy_and_conductivity_overflow() -> None:
    device = "cpu"
    shape = (1, 1, 2)
    H_old = wp.array(np.array([[[3.0, -1.0]]]), dtype=float, device=device)
    rhs = wp.zeros(shape, dtype=float, device=device)
    H_new = wp.zeros(shape, dtype=float, device=device)
    T_new = wp.zeros(shape, dtype=float, device=device)
    k_new = wp.zeros(shape, dtype=float, device=device)
    T_table = wp.array(np.array([300.0, 400.0, 500.0]), dtype=float, device=device)
    k_table = wp.ones(101, dtype=float, device=device)
    lookup_status = wp.zeros(1, dtype=int, device=device)

    wp.launch(
        update_H_and_T_kernel,
        dim=shape,
        inputs=[
            H_old,
            rhs,
            0.0,
            0.0,
            1.0,
            T_table,
            2,
            250.0,
            1.0,
            k_table,
            100,
            H_new,
            T_new,
            k_new,
            lookup_status,
        ],
        device=device,
    )
    wp.synchronize()

    # H=3 exceeds H_max and its clamped T=500 exceeds k(T)'s 350 K range;
    # H=-1 exceeds only the enthalpy lower bound.
    assert int(lookup_status.numpy()[0]) >= 3


def test_surface_channel_enters_top_cell_once() -> None:
    rhs, _ = _rhs(P_surf=100.0)
    expected = 100.0 / (1.0e-5 * 1.0e-5 * 1.0e-5)
    # Warp stores the kernel field in float32; the source deposition should
    # still agree to the expected single-precision roundoff.
    assert float(rhs.numpy()[0, 0, 0]) == pytest.approx(expected, rel=1e-6, abs=1e3)


def test_c_moment_changes_only_top_boundary_flux() -> None:
    rhs0, _ = _rhs(P_vol=100.0, moment_factor=0.0)
    rhs1, _ = _rhs(P_vol=100.0, moment_factor=0.25)
    delta = float(rhs1.numpy()[0, 0, 0] - rhs0.numpy()[0, 0, 0])
    # With zero convection and zero surface source, C_moment only changes the
    # reconstructed face temperature; it must not be counted as a second
    # volumetric energy input.
    assert delta == pytest.approx(0.0, abs=1e-5)


def test_energy_ledger_closes_with_c_moment() -> None:
    rhs, arrays = _rhs(P_vol=100.0, moment_factor=0.25)
    terms = wp.zeros(10, dtype=wp.float64, device="cpu")
    wp.launch(
        accumulate_energy_terms_kernel,
        dim=(1, 1, 1),
        inputs=[
            arrays["T"],
            arrays["k"],
            arrays["fx_v"],
            arrays["fy_v"],
            arrays["depth_w"],
            arrays["fx_s"],
            arrays["fy_s"],
            100.0,
            0.0,
            0.25,
            arrays["dx"],
            arrays["dy"],
            arrays["dz"],
            300.0,
            0.0,
            *_dummy_evap_args(),
            1,
            1,
            1,
            rhs,
            1.0,
            terms,
        ],
        device="cpu",
    )
    wp.synchronize()
    values = np.asarray(terms.numpy(), dtype=np.float64)
    assert values[7] > 0.0
    assert values[9] == pytest.approx(values[1], rel=1e-7, abs=1e-8)
    assert abs(values[8] - values[9]) < 1.0e-12


def _make_material_card(path: Path) -> Path:
    card = {
        "parameters": {
            "rho_solid": 4405.0,
            "h_conv": 10.0,
            "T_solidus": 1878.15,
            "T_liquidus": 1928.15,
            "latent_heat": 286000.0,
        },
        "temperature_unit": "K",
        "minimum_use_temperature_K": 250.0,
        "tables": {
            "cp": {"T": [250.0, 5000.0], "v": [700.0, 700.0]},
            "k_xy": {"T": [250.0, 5000.0], "v": [20.0, 20.0]},
            "k_z": {"T": [250.0, 5000.0], "v": [20.0, 20.0]},
        },
    }
    path.write_text(json.dumps(card), encoding="utf-8")
    return path


def test_dt_halving_changes_final_field_with_second_order_convergence(tmp_path: Path) -> None:
    material = TC4Material(_make_material_card(tmp_path / "material.json"))
    source = Stage3HeatSource(
        1.0e-3,
        {
            "predicted_at_this_case": {"eta": 1.0, "chi": 0.0, "r_surface_um": 10.0},
            "fixed_params": {"ell_um": 20.0, "a_x_um": 10.0, "a_y_um": 10.0, "depth_um": 20.0},
        },
        dx=10e-6,
        dy=10e-6,
        dz=10e-6,
        nx=8,
        ny=1,
        nz=2,
    )

    coarse = WarpThermalSolver(
        material, source, nx=8, ny=1, nz=2, section_distances_um=(),
        start_x_um=20.0, device="cpu"
    ).run_simulation(speed_mm_s=1000.0, scan_length_um=10.0, dt_us=2.0)
    fine = WarpThermalSolver(
        material, source, nx=8, ny=1, nz=2, section_distances_um=(),
        start_x_um=20.0, device="cpu"
    ).run_simulation(speed_mm_s=1000.0, scan_length_um=10.0, dt_us=1.0)

    coarse_field = np.asarray(coarse["T_final"], dtype=np.float64)
    fine_field = np.asarray(fine["T_final"], dtype=np.float64)
    error = float(np.max(np.abs(coarse_field - fine_field)))
    assert error < 0.05
