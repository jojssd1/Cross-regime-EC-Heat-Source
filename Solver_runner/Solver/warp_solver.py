"""
NVIDIA Warp High-Performance 3D Thermal Melt Pool Solver for LPBF.
Fully GPU-resident, zero-sync time advancement with:
  - Non-linear temperature-dependent thermal conductivity k(T)
  - Nonlinear enthalpy formulation with fusion latent heat
  - Stage 3 separated surface/volume structured heat source
  - Half-y symmetry domain with local-k half-cell flat-face closure
  - Continuous on-device peak temperature tracking for fixed sections
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Sequence
import numpy as np
import warp as wp

from materials import TC4Material
from heat_source import Stage3HeatSource
from evaporation import TC4EvaporationCard

wp.init()


@wp.func
def _evap_log_pressure(
    table: wp.array2d(dtype=float),
    species: int,
    T: float,
    T_min: float,
    inv_dT: float,
    n_table: int
) -> float:
    idx_f = (T - T_min) * inv_dT
    idx = wp.clamp(int(idx_f), 0, n_table - 2)
    # Keep direct table evaluation bounded even if a caller supplies a
    # temperature outside the evaporation table range.  The surface solver
    # separately reports an out-of-range balance; this prevents silent
    # linear extrapolation from contaminating the heat flux before that
    # status is consumed.
    frac = wp.clamp(idx_f - float(idx), 0.0, 1.0)
    return (1.0 - frac) * table[species, idx] + frac * table[species, idx + 1]


@wp.func
def _evap_heat_flux(
    T: float,
    log_p_table: wp.array2d(dtype=float),
    latent_table: wp.array2d(dtype=float),
    molar_mass: wp.array(dtype=float),
    mole_fraction: wp.array(dtype=float),
    gamma: float,
    alpha_e: float,
    alpha_c: float,
    p_back: float,
    gas_constant: float,
    liquidus: float,
    solidus: float,
    T_min: float,
    inv_dT: float,
    n_table: int
) -> float:
    if T < T_min:
        return 0.0

    liquid_s = wp.clamp((T - solidus) / (liquidus - solidus), 0.0, 1.0)
    liquid_fraction = liquid_s * liquid_s * (3.0 - 2.0 * liquid_s)
    if liquid_fraction <= 0.0:
        return 0.0

    heat_flux = 0.0
    for species in range(3):
        log_p = _evap_log_pressure(log_p_table, species, T, T_min, inv_dT, n_table)
        latent = _evap_log_pressure(latent_table, species, T, T_min, inv_dT, n_table)
        p_drive = alpha_e * gamma * mole_fraction[species] * wp.exp(log_p) - alpha_c * p_back
        if p_drive > 0.0:
            mdot = liquid_fraction * p_drive * wp.sqrt(
                molar_mass[species] / (2.0 * 3.141592653589793 * gas_constant * T)
            )
            heat_flux = heat_flux + mdot * latent
    return heat_flux


@wp.func
def _surface_balance(
    T_surface: float,
    T_cell: float,
    conductance: float,
    q_surf: float,
    C_moment: float,
    T_sub: float,
    h_conv: float,
    liquidus: float,
    solidus: float,
    evaporation_enabled: int,
    log_p_table: wp.array2d(dtype=float),
    latent_table: wp.array2d(dtype=float),
    molar_mass: wp.array(dtype=float),
    mole_fraction: wp.array(dtype=float),
    gamma: float,
    alpha_e: float,
    alpha_c: float,
    p_back: float,
    gas_constant: float,
    T_min: float,
    inv_dT: float,
    n_table: int
) -> float:
    q_evap = 0.0
    if evaporation_enabled != 0:
        q_evap = _evap_heat_flux(
            T_surface, log_p_table, latent_table, molar_mass, mole_fraction,
            gamma, alpha_e, alpha_c, p_back, gas_constant, liquidus, solidus,
            T_min, inv_dT, n_table
        )
    return (conductance * (T_cell - T_surface) + q_surf + C_moment
            - h_conv * (T_surface - T_sub) - q_evap)


@wp.func
def _solve_surface_temperature(
    T_cell: float,
    k_cell: float,
    dz: float,
    q_surf: float,
    C_moment: float,
    T_sub: float,
    h_conv: float,
    liquidus: float,
    solidus: float,
    evaporation_enabled: int,
    log_p_table: wp.array2d(dtype=float),
    latent_table: wp.array2d(dtype=float),
    molar_mass: wp.array(dtype=float),
    mole_fraction: wp.array(dtype=float),
    gamma: float,
    alpha_e: float,
    alpha_c: float,
    p_back: float,
    gas_constant: float,
    T_min: float,
    T_max: float,
    T_split: float,
    inv_dT: float,
    n_table: int
) -> float:
    conductance = k_cell / (0.5 * dz)
    lo = T_sub
    hi = T_max
    f_lo = _surface_balance(
        lo, T_cell, conductance, q_surf, C_moment, T_sub, h_conv,
        liquidus, solidus, evaporation_enabled, log_p_table, latent_table,
        molar_mass, mole_fraction, gamma, alpha_e, alpha_c, p_back,
        gas_constant, T_min, inv_dT, n_table
    )
    if f_lo <= 0.0:
        return lo
    # Preserve the card's decreasing-flux guard tail. A low-temperature
    # stable root can exist even when the 8000 K residual is positive.
    if lo < T_split and T_split < hi:
        f_split = _surface_balance(
            T_split, T_cell, conductance, q_surf, C_moment, T_sub, h_conv,
            liquidus, solidus, evaporation_enabled, log_p_table, latent_table,
            molar_mass, mole_fraction, gamma, alpha_e, alpha_c, p_back,
            gas_constant, T_min, inv_dT, n_table
        )
        if f_split <= 0.0:
            hi = T_split
        else:
            lo = T_split
    f_hi = _surface_balance(
        hi, T_cell, conductance, q_surf, C_moment, T_sub, h_conv,
        liquidus, solidus, evaporation_enabled, log_p_table, latent_table,
        molar_mass, mole_fraction, gamma, alpha_e, alpha_c, p_back,
        gas_constant, T_min, inv_dT, n_table
    )
    if f_hi >= 0.0:
        return hi
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        f_mid = _surface_balance(
            mid, T_cell, conductance, q_surf, C_moment, T_sub, h_conv,
            liquidus, solidus, evaporation_enabled, log_p_table, latent_table,
            molar_mass, mole_fraction, gamma, alpha_e, alpha_c, p_back,
            gas_constant, T_min, inv_dT, n_table
        )
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@wp.kernel
def clear_evaporation_status_kernel(status: wp.array2d(dtype=int)):
    i, j = wp.tid()
    status[i, j] = 0


@wp.kernel
def update_global_temperature_peak_kernel(
    T: wp.array3d(dtype=float),
    global_peak: wp.array(dtype=float),
):
    """Accumulate the maximum cell temperature without a host copy."""
    i, j, k = wp.tid()
    wp.atomic_max(global_peak, 0, T[i, j, k])


@wp.kernel
def compute_rhs_kernel(
    T: wp.array3d(dtype=float),
    k_field: wp.array3d(dtype=float),
    fx_v: wp.array(dtype=float),
    fy_v: wp.array(dtype=float),
    depth_w: wp.array(dtype=float),
    fx_s: wp.array(dtype=float),
    fy_s: wp.array(dtype=float),
    P_vol: float,
    P_surf: float,
    moment_factor: float,
    dx: float,
    dy: float,
    dz: float,
    T_sub: float,
    h_conv: float,
    liquidus: float,
    solidus: float,
    evaporation_enabled: int,
    evap_log_p_table: wp.array2d(dtype=float),
    evap_latent_table: wp.array2d(dtype=float),
    evap_molar_mass: wp.array(dtype=float),
    evap_mole_fraction: wp.array(dtype=float),
    evap_gamma: float,
    evap_alpha_e: float,
    evap_alpha_c: float,
    evap_p_back: float,
    evap_gas_constant: float,
    evap_T_min: float,
    evap_T_max: float,
    evap_T_split: float,
    evap_inv_dT: float,
    evap_n_table: int,
    evap_status: wp.array2d(dtype=int),
    nx: int,
    ny: int,
    nz: int,
    rhs: wp.array3d(dtype=float)
):
    i, j, k = wp.tid()

    Tc = T[i, j, k]
    kc = k_field[i, j, k]

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    # --- Flux in X direction ---
    # Face i - 1/2
    if i > 0:
        km = k_field[i - 1, j, k]
        k_face_m = 2.0 * km * kc / (km + kc)
        flux_x_m = k_face_m * (T[i - 1, j, k] - Tc) * inv_dx2
    else:
        flux_x_m = -h_conv * (Tc - T_sub) / dx

    # Face i + 1/2
    if i < nx - 1:
        kp = k_field[i + 1, j, k]
        k_face_p = 2.0 * kp * kc / (kp + kc)
        flux_x_p = k_face_p * (T[i + 1, j, k] - Tc) * inv_dx2
    else:
        flux_x_p = -h_conv * (Tc - T_sub) / dx

    # --- Flux in Y direction ---
    # Face j - 1/2: half-y symmetry at j = 0 (adiabatic)
    if j > 0:
        km = k_field[i, j - 1, k]
        k_face_m = 2.0 * km * kc / (km + kc)
        flux_y_m = k_face_m * (T[i, j - 1, k] - Tc) * inv_dy2
    else:
        flux_y_m = 0.0

    # Face j + 1/2
    if j < ny - 1:
        kp = k_field[i, j + 1, k]
        k_face_p = 2.0 * kp * kc / (kp + kc)
        flux_y_p = k_face_p * (T[i, j + 1, k] - Tc) * inv_dy2
    else:
        flux_y_p = -h_conv * (Tc - T_sub) / dy

    # --- Flux in Z direction ---
    # Face k - 1/2: Bottom substrate conduction at distance dz/2
    if k > 0:
        km = k_field[i, j, k - 1]
        k_face_m = 2.0 * km * kc / (km + kc)
        flux_z_m = k_face_m * (T[i, j, k - 1] - Tc) * inv_dz2
    else:
        flux_z_m = kc * (T_sub - Tc) / (0.5 * dz * dz)

    # Face k + 1/2: Top surface (laser + boundary loss closure)
    if k < nz - 1:
        kp = k_field[i, j, k + 1]
        k_face_p = 2.0 * kp * kc / (kp + kc)
        flux_z_p = k_face_p * (T[i, j, k + 1] - Tc) * inv_dz2
    else:
        area = dx * dy
        q_surf = (P_surf * fx_s[i] * fy_s[j]) / area
        C_moment = (P_vol * fx_v[i] * fy_v[j]) * moment_factor

        # Local-k half-cell closure for Ts; this is not a full integral-k
        # Kirchhoff reconstruction. Its approximation error is mesh-dependent.
        G = kc / (0.5 * dz)
        if evaporation_enabled != 0:
            f_max = _surface_balance(
                evap_T_max, Tc, G, q_surf, C_moment, T_sub, h_conv,
                liquidus, solidus, evaporation_enabled, evap_log_p_table,
                evap_latent_table, evap_molar_mass, evap_mole_fraction,
                evap_gamma, evap_alpha_e, evap_alpha_c, evap_p_back,
                evap_gas_constant, evap_T_min, evap_inv_dT, evap_n_table
            )
            if T_sub < evap_T_split and evap_T_split < evap_T_max:
                f_split = _surface_balance(
                    evap_T_split, Tc, G, q_surf, C_moment, T_sub, h_conv,
                    liquidus, solidus, evaporation_enabled, evap_log_p_table,
                    evap_latent_table, evap_molar_mass, evap_mole_fraction,
                    evap_gamma, evap_alpha_e, evap_alpha_c, evap_p_back,
                    evap_gas_constant, evap_T_min, evap_inv_dT, evap_n_table
                )
                f_max = wp.min(f_max, f_split)
            if f_max > 0.0:
                evap_status[i, j] = 1
            Ts = _solve_surface_temperature(
                Tc, kc, dz, q_surf, C_moment, T_sub, h_conv,
                liquidus, solidus, evaporation_enabled, evap_log_p_table,
                evap_latent_table, evap_molar_mass, evap_mole_fraction,
                evap_gamma, evap_alpha_e, evap_alpha_c, evap_p_back,
                evap_gas_constant, evap_T_min, evap_T_max, evap_T_split, evap_inv_dT,
                evap_n_table
            )
        else:
            Ts = (G * Tc + h_conv * T_sub + q_surf + C_moment) / (G + h_conv)

        # Net boundary heat flux entering through top surface
        q_net = q_surf - h_conv * (Ts - T_sub)
        if evaporation_enabled != 0:
            q_net = q_net - _evap_heat_flux(
                Ts, evap_log_p_table, evap_latent_table, evap_molar_mass,
                evap_mole_fraction, evap_gamma, evap_alpha_e, evap_alpha_c,
                evap_p_back, evap_gas_constant, liquidus, solidus,
                evap_T_min, evap_inv_dT, evap_n_table
            )
        flux_z_p = q_net / dz

    # Volumetric source
    cell_vol = dx * dy * dz
    q_vol = (P_vol * fx_v[i] * fy_v[j] * depth_w[k]) / cell_vol

    rhs[i, j, k] = flux_x_m + flux_x_p + flux_y_m + flux_y_p + flux_z_m + flux_z_p + q_vol


@wp.kernel
def accumulate_energy_terms_kernel(
    T: wp.array3d(dtype=float),
    k_field: wp.array3d(dtype=float),
    fx_v: wp.array(dtype=float),
    fy_v: wp.array(dtype=float),
    depth_w: wp.array(dtype=float),
    fx_s: wp.array(dtype=float),
    fy_s: wp.array(dtype=float),
    P_vol: float,
    P_surf: float,
    moment_factor: float,
    dx: float,
    dy: float,
    dz: float,
    T_sub: float,
    h_conv: float,
    liquidus: float,
    solidus: float,
    evaporation_enabled: int,
    evap_log_p_table: wp.array2d(dtype=float),
    evap_latent_table: wp.array2d(dtype=float),
    evap_molar_mass: wp.array(dtype=float),
    evap_mole_fraction: wp.array(dtype=float),
    evap_gamma: float,
    evap_alpha_e: float,
    evap_alpha_c: float,
    evap_p_back: float,
    evap_gas_constant: float,
    evap_T_min: float,
    evap_T_max: float,
    evap_T_split: float,
    evap_inv_dT: float,
    evap_n_table: int,
    nx: int,
    ny: int,
    nz: int,
    rhs: wp.array3d(dtype=float),
    weight_s: float,
    # Accumulate diagnostics in float64 because millions of signed cell/stage
    # contributions otherwise lose several basis points to float32 cancellation.
    terms: wp.array(dtype=wp.float64),
):
    """Accumulate stage-wise power terms into Joule totals.

    Terms are signed as power losses (positive out of the domain) and are
    evaluated on the same discrete stencil as compute_rhs_kernel.  The
    half-domain is intentionally not mirrored here; callers may apply a factor
    of two only when they explicitly need a full symmetric-domain budget.
    """
    i, j, k = wp.tid()
    Tc = T[i, j, k]
    kc = k_field[i, j, k]
    area = dx * dy
    volume = area * dz

    surface_input = 0.0
    volume_input = P_vol * fx_v[i] * fy_v[j] * depth_w[k]
    x_conv_loss = 0.0
    y_conv_loss = 0.0
    bottom_conduction_loss = 0.0
    top_convection_loss = 0.0
    evaporation_loss = 0.0
    moment_correction = 0.0
    top_net_power = 0.0

    if i == 0:
        x_conv_loss = x_conv_loss + h_conv * (Tc - T_sub) * dy * dz
    if i == nx - 1:
        x_conv_loss = x_conv_loss + h_conv * (Tc - T_sub) * dy * dz
    if j == ny - 1:
        y_conv_loss = y_conv_loss + h_conv * (Tc - T_sub) * dx * dz
    if k == 0:
        bottom_conduction_loss = kc * (Tc - T_sub) / (0.5 * dz) * area

    if k == nz - 1:
        q_surf = (P_surf * fx_s[i] * fy_s[j]) / area
        C_moment = (P_vol * fx_v[i] * fy_v[j]) * moment_factor
        G = kc / (0.5 * dz)
        if evaporation_enabled != 0:
            Ts = _solve_surface_temperature(
                Tc, kc, dz, q_surf, C_moment, T_sub, h_conv,
                liquidus, solidus, evaporation_enabled, evap_log_p_table,
                evap_latent_table, evap_molar_mass, evap_mole_fraction,
                evap_gamma, evap_alpha_e, evap_alpha_c, evap_p_back,
                evap_gas_constant, evap_T_min, evap_T_max, evap_T_split, evap_inv_dT,
                evap_n_table
            )
            q_evap = _evap_heat_flux(
                Ts, evap_log_p_table, evap_latent_table, evap_molar_mass,
                evap_mole_fraction, evap_gamma, evap_alpha_e, evap_alpha_c,
                evap_p_back, evap_gas_constant, liquidus, solidus,
                evap_T_min, evap_inv_dT, evap_n_table
            )
        else:
            Ts = (G * Tc + h_conv * T_sub + q_surf + C_moment) / (G + h_conv)
            q_evap = 0.0
        surface_input = P_surf * fx_s[i] * fy_s[j]
        top_convection_loss = h_conv * (Ts - T_sub) * area
        evaporation_loss = q_evap * area
        moment_correction = C_moment * area
        top_net_power = surface_input - top_convection_loss - evaporation_loss

    # C_moment reconstructs the surface temperature from the top half-cell
    # source distribution.  The full volumetric source is already included in
    # volume_input/q_vol, so C_moment is diagnostic only and must not be added
    # as a second external energy input.
    expected_net_power = (
        volume_input + top_net_power
        - x_conv_loss - y_conv_loss - bottom_conduction_loss
    )
    rhs_power = rhs[i, j, k] * volume
    weight_s64 = wp.float64(weight_s)
    wp.atomic_add(terms, 0, weight_s64 * wp.float64(surface_input))
    wp.atomic_add(terms, 1, weight_s64 * wp.float64(volume_input))
    wp.atomic_add(terms, 2, weight_s64 * wp.float64(x_conv_loss))
    wp.atomic_add(terms, 3, weight_s64 * wp.float64(y_conv_loss))
    wp.atomic_add(terms, 4, weight_s64 * wp.float64(bottom_conduction_loss))
    wp.atomic_add(terms, 5, weight_s64 * wp.float64(top_convection_loss))
    wp.atomic_add(terms, 6, weight_s64 * wp.float64(evaporation_loss))
    wp.atomic_add(terms, 7, weight_s64 * wp.float64(moment_correction))
    wp.atomic_add(terms, 8, weight_s64 * wp.float64(rhs_power))
    wp.atomic_add(terms, 9, weight_s64 * wp.float64(expected_net_power))


@wp.kernel
def update_H_and_T_kernel(
    H_old: wp.array3d(dtype=float),
    rhs: wp.array3d(dtype=float),
    dt: float,
    H_min: float,
    inv_dH: float,
    T_table: wp.array(dtype=float),
    N_minus_1: int,
    T_k_min: float,
    inv_dT_k: float,
    k_table: wp.array(dtype=float),
    N_k_minus_1: int,
    H_new: wp.array3d(dtype=float),
    T_new: wp.array3d(dtype=float),
    k_new: wp.array3d(dtype=float),
    lookup_status: wp.array(dtype=int)
):
    i, j, k = wp.tid()
    H_val = H_old[i, j, k] + dt * rhs[i, j, k]
    H_new[i, j, k] = H_val

    H_max = H_min + float(N_minus_1) / inv_dH
    if H_val < H_min or H_val > H_max:
        wp.atomic_add(lookup_status, 0, 1)

    # Invert T from H
    idx_f = wp.clamp((H_val - H_min) * inv_dH, 0.0, float(N_minus_1))
    idx = wp.clamp(int(idx_f), 0, N_minus_1 - 1)
    frac = wp.clamp(idx_f - float(idx), 0.0, 1.0)
    T_val = (1.0 - frac) * T_table[idx] + frac * T_table[idx + 1]
    T_new[i, j, k] = T_val

    # Lookup k from T
    T_k_max = T_k_min + float(N_k_minus_1) / inv_dT_k
    if T_val < T_k_min or T_val > T_k_max:
        wp.atomic_add(lookup_status, 0, 1)
    idx_k_f = wp.clamp((T_val - T_k_min) * inv_dT_k, 0.0, float(N_k_minus_1))
    idx_k = wp.clamp(int(idx_k_f), 0, N_k_minus_1 - 1)
    frac_k = wp.clamp(idx_k_f - float(idx_k), 0.0, 1.0)
    k_new[i, j, k] = (1.0 - frac_k) * k_table[idx_k] + frac_k * k_table[idx_k + 1]


@wp.kernel
def rk2_final_step_kernel(
    H_old: wp.array3d(dtype=float),
    rhs1: wp.array3d(dtype=float),
    rhs2: wp.array3d(dtype=float),
    dt: float,
    H_min: float,
    inv_dH: float,
    T_table: wp.array(dtype=float),
    N_minus_1: int,
    T_k_min: float,
    inv_dT_k: float,
    k_table: wp.array(dtype=float),
    N_k_minus_1: int,
    H_new: wp.array3d(dtype=float),
    T_new: wp.array3d(dtype=float),
    k_new: wp.array3d(dtype=float),
    lookup_status: wp.array(dtype=int)
):
    i, j, k = wp.tid()
    H_val = H_old[i, j, k] + 0.5 * dt * (rhs1[i, j, k] + rhs2[i, j, k])
    H_new[i, j, k] = H_val

    H_max = H_min + float(N_minus_1) / inv_dH
    if H_val < H_min or H_val > H_max:
        wp.atomic_add(lookup_status, 0, 1)

    # Invert T from H
    idx_f = wp.clamp((H_val - H_min) * inv_dH, 0.0, float(N_minus_1))
    idx = wp.clamp(int(idx_f), 0, N_minus_1 - 1)
    frac = wp.clamp(idx_f - float(idx), 0.0, 1.0)
    T_val = (1.0 - frac) * T_table[idx] + frac * T_table[idx + 1]
    T_new[i, j, k] = T_val

    # Lookup k from T
    T_k_max = T_k_min + float(N_k_minus_1) / inv_dT_k
    if T_val < T_k_min or T_val > T_k_max:
        wp.atomic_add(lookup_status, 0, 1)
    idx_k_f = wp.clamp((T_val - T_k_min) * inv_dT_k, 0.0, float(N_k_minus_1))
    idx_k = wp.clamp(int(idx_k_f), 0, N_k_minus_1 - 1)
    frac_k = wp.clamp(idx_k_f - float(idx_k), 0.0, 1.0)
    k_new[i, j, k] = (1.0 - frac_k) * k_table[idx_k] + frac_k * k_table[idx_k + 1]


@wp.kernel
def update_section_peaks_kernel(
    T: wp.array3d(dtype=float),
    k_field: wp.array3d(dtype=float),
    fx_s: wp.array(dtype=float),
    fy_s: wp.array(dtype=float),
    fx_v: wp.array(dtype=float),
    fy_v: wp.array(dtype=float),
    P_vol: float,
    P_surf: float,
    moment_factor: float,
    dx: float,
    dy: float,
    dz: float,
    T_sub: float,
    h_conv: float,
    liquidus: float,
    solidus: float,
    evaporation_enabled: int,
    evap_log_p_table: wp.array2d(dtype=float),
    evap_latent_table: wp.array2d(dtype=float),
    evap_molar_mass: wp.array(dtype=float),
    evap_mole_fraction: wp.array(dtype=float),
    evap_gamma: float,
    evap_alpha_e: float,
    evap_alpha_c: float,
    evap_p_back: float,
    evap_gas_constant: float,
    evap_T_min: float,
    evap_T_max: float,
    evap_T_split: float,
    evap_inv_dT: float,
    evap_n_table: int,
    nz: int,
    section_i_left: int,
    section_i_right: int,
    section_alpha: float,
    section_id: int,
    T_peaks: wp.array3d(dtype=float),
    T_face_peaks: wp.array2d(dtype=float)
):
    j, k = wp.tid()
    # Interpolate interior slice at section_x
    T_left = T[section_i_left, j, k]
    T_right = T[section_i_right, j, k]
    T_val = (1.0 - section_alpha) * T_left + section_alpha * T_right

    if T_val > T_peaks[section_id, j, k]:
        T_peaks[section_id, j, k] = T_val

    # If at top cell, also update face temperature peak
    if k == nz - 1:
        area = dx * dy
        G_l = k_field[section_i_left, j, k] / (0.5 * dz)
        qs_l = (P_surf * fx_s[section_i_left] * fy_s[j]) / area
        cm_l = (P_vol * fx_v[section_i_left] * fy_v[j]) * moment_factor
        if evaporation_enabled != 0:
            Ts_l = _solve_surface_temperature(
                T_left, k_field[section_i_left, j, k], dz, qs_l, cm_l,
                T_sub, h_conv, liquidus, solidus, evaporation_enabled,
                evap_log_p_table, evap_latent_table, evap_molar_mass,
                evap_mole_fraction, evap_gamma, evap_alpha_e, evap_alpha_c,
                evap_p_back, evap_gas_constant, evap_T_min, evap_T_max, evap_T_split,
                evap_inv_dT, evap_n_table
            )
        else:
            Ts_l = (G_l * T_left + h_conv * T_sub + qs_l + cm_l) / (G_l + h_conv)

        G_r = k_field[section_i_right, j, k] / (0.5 * dz)
        qs_r = (P_surf * fx_s[section_i_right] * fy_s[j]) / area
        cm_r = (P_vol * fx_v[section_i_right] * fy_v[j]) * moment_factor
        if evaporation_enabled != 0:
            Ts_r = _solve_surface_temperature(
                T_right, k_field[section_i_right, j, k], dz, qs_r, cm_r,
                T_sub, h_conv, liquidus, solidus, evaporation_enabled,
                evap_log_p_table, evap_latent_table, evap_molar_mass,
                evap_mole_fraction, evap_gamma, evap_alpha_e, evap_alpha_c,
                evap_p_back, evap_gas_constant, evap_T_min, evap_T_max, evap_T_split,
                evap_inv_dT, evap_n_table
            )
        else:
            Ts_r = (G_r * T_right + h_conv * T_sub + qs_r + cm_r) / (G_r + h_conv)

        Ts_val = (1.0 - section_alpha) * Ts_l + section_alpha * Ts_r
        if Ts_val > T_face_peaks[section_id, j]:
            T_face_peaks[section_id, j] = Ts_val


class WarpThermalSolver:
    def __init__(
        self,
        material: TC4Material,
        source: Stage3HeatSource,
        nx: int = 140,
        ny: int = 20,
        nz: int = 40,
        dx: float = 10e-6,
        dy: float = 10e-6,
        dz: float = 10e-6,
        section_distances_um: Sequence[float] = (505.0, 605.0, 705.0),
        start_x_um: float = 200.0,
        device: str = "cuda:0",
        evaporation: TC4EvaporationCard | None = None
    ):
        self.material = material
        self.source = source
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx, self.dy, self.dz = dx, dy, dz
        self.device = device
        self.evaporation = evaporation
        self.evaporation_enabled = int(evaporation is not None)
        self.shape = (nx, ny, nz)
        self.start_x = start_x_um * 1e-6
        self.section_distances = [float(d) for d in section_distances_um]
        self.section_positions = [self.start_x + d * 1e-6 for d in self.section_distances]
        self.num_sections = len(self.section_positions)

        # Precompute section interpolation indices and weights
        self.section_indices = []
        for x_pos in self.section_positions:
            idx_f = x_pos / self.dx - 0.5
            i_left = max(0, min(self.nx - 1, int(math.floor(idx_f))))
            i_right = min(i_left + 1, self.nx - 1)
            alpha = max(0.0, min(1.0, idx_f - i_left))
            self.section_indices.append((i_left, i_right, alpha))

        # Setup lookup tables for GPU
        self._setup_lookup_tables()

        # Allocate 3D simulation fields on device
        self.T = wp.full(shape=self.shape, value=material.T_sub, dtype=float, device=device)
        self.H = wp.zeros(shape=self.shape, dtype=float, device=device)
        self.k_field = wp.full(shape=self.shape, value=float(material.k(material.T_sub)), dtype=float, device=device)

        # Work buffers for RK2
        self.rhs1 = wp.zeros(shape=self.shape, dtype=float, device=device)
        self.rhs2 = wp.zeros(shape=self.shape, dtype=float, device=device)
        self.H_pred = wp.zeros(shape=self.shape, dtype=float, device=device)
        self.T_pred = wp.zeros(shape=self.shape, dtype=float, device=device)
        self.k_pred = wp.zeros(shape=self.shape, dtype=float, device=device)
        self.lookup_status = wp.zeros(shape=1, dtype=int, device=device)
        # Device-side scan peak; avoids copying the full field every macro step
        # when thermal-history export is disabled.
        self.global_temperature_peak = wp.full(
            shape=1, value=material.T_sub, dtype=float, device=device
        )
        # Energy terms accumulated as Joules over both RK2 stages.  Indices:
        # surface input, volume input, x/y convection, bottom conduction,
        # top convection, evaporation, moment correction, RHS power, expected
        # discrete net power.
        self.energy_terms = wp.zeros(shape=10, dtype=wp.float64, device=device)

        # Constant depth weights array on device
        self.depth_w_wp = wp.array(source.depth_weights.astype(np.float32), dtype=float, device=device)

        if evaporation is not None:
            evap_grid, log_p, latent, molar_mass, mole_fraction = evaporation.warp_tables()
            self.evap_gamma = evaporation.gamma
            self.evap_alpha_e = evaporation.alpha_e
            self.evap_alpha_c = evaporation.alpha_c
            self.evap_p_back = evaporation.metal_vapor_partial_pressure_Pa
            self.evap_gas_constant = evaporation.gas_constant_J_mol_K
            self.evap_T_min = float(evap_grid[0])
            self.evap_T_max = float(evap_grid[-1])
            self.evap_T_split = float(evaporation.surface_bracket_split_K)
            if self.evap_T_split < self.evap_T_max and self.evap_T_split <= material.T_liquidus:
                raise ValueError("evaporation guard breakpoint must be above liquidus")
            self.evap_n_table = log_p.shape[1]
            if len(evap_grid) < 2 or not np.allclose(
                np.diff(evap_grid), float(evap_grid[1] - evap_grid[0]), rtol=1e-6, atol=1e-6
            ):
                raise ValueError("evaporation Warp table must be uniformly spaced")
            self.evap_inv_dT = 1.0 / float(evap_grid[1] - evap_grid[0])
        else:
            log_p = np.zeros((3, 2), dtype=np.float32)
            latent = np.zeros((3, 2), dtype=np.float32)
            molar_mass = np.ones(3, dtype=np.float32)
            mole_fraction = np.zeros(3, dtype=np.float32)
            self.evap_gamma = 1.0
            self.evap_alpha_e = 0.0
            self.evap_alpha_c = 0.0
            self.evap_p_back = 0.0
            self.evap_gas_constant = 8.31446261815324
            self.evap_T_min, self.evap_T_max = 0.0, 10000.0
            self.evap_T_split = self.evap_T_max
            self.evap_n_table = 2
            self.evap_inv_dT = 1.0
        self.evap_log_p_table_wp = wp.array(log_p, dtype=float, device=device)
        self.evap_latent_table_wp = wp.array(latent, dtype=float, device=device)
        self.evap_molar_mass_wp = wp.array(molar_mass, dtype=float, device=device)
        self.evap_mole_fraction_wp = wp.array(mole_fraction, dtype=float, device=device)
        self.evaporation_status = wp.zeros(shape=(nx, ny), dtype=int, device=device)
        self.evap_kernel_args = [
            material.T_liquidus, material.T_solidus, self.evaporation_enabled,
            self.evap_log_p_table_wp, self.evap_latent_table_wp,
            self.evap_molar_mass_wp, self.evap_mole_fraction_wp,
            self.evap_gamma, self.evap_alpha_e, self.evap_alpha_c,
            self.evap_p_back, self.evap_gas_constant, self.evap_T_min,
            self.evap_T_max, self.evap_T_split, self.evap_inv_dT, self.evap_n_table,
        ]

        # Section peak tracking arrays on device
        self.T_peaks = wp.full(shape=(self.num_sections, self.ny, self.nz), value=material.T_sub, dtype=float, device=device)
        self.T_face_peaks = wp.full(shape=(self.num_sections, self.ny), value=material.T_sub, dtype=float, device=device)

    def _setup_lookup_tables(self):
        # 1. Uniform H -> T table (20,000 points)
        H_min = float(self.material.H_table[0])
        H_max = float(self.material.H_table[-1])
        N_H = 20000
        H_uniform = np.linspace(H_min, H_max, N_H, dtype=np.float64)
        T_uniform = np.interp(H_uniform, self.material.H_table, self.material.T_table).astype(np.float32)

        self.H_min = H_min
        self.dH = (H_max - H_min) / (N_H - 1)
        self.inv_dH = 1.0 / self.dH
        self.N_H_minus_1 = N_H - 1
        self.T_table_wp = wp.array(T_uniform, dtype=float, device=self.device)

        # 2. Cover the same numerical temperature domain as H -> T.
        # This preserves the material object's declared endpoint-hold law;
        # the domain follows the selected material (8000 K for production).
        T_k_min = float(self.material.T_table[0])
        T_k_max = float(self.material.T_table[-1])
        N_k = int(math.ceil(T_k_max - T_k_min)) + 1
        T_k_uniform = np.linspace(T_k_min, T_k_max, N_k, dtype=np.float64)
        k_uniform = self.material.k(T_k_uniform).astype(np.float32)

        self.T_k_min = T_k_min
        self.dT_k = (T_k_max - T_k_min) / (N_k - 1)
        self.inv_dT_k = 1.0 / self.dT_k
        self.N_k_minus_1 = N_k - 1
        self.k_table_wp = wp.array(k_uniform, dtype=float, device=self.device)

    def run_simulation(
        self,
        speed_mm_s: float,
        scan_length_um: float = 1000.0,
        dt_us: float = 1.0,
        substeps: int = 2,
        cool_us: float = 0.0,
        history_callback: Callable[[float, np.ndarray], None] | None = None,
        history_stride: int = 1,
        energy_diagnostics: bool = False,
        temperature_diagnostics: bool = True,
        fail_fast_every_steps: int = 0,
    ) -> dict:
        """
        Advance the simulation through the full scan track.
        """
        if speed_mm_s <= 0 or scan_length_um <= 0 or dt_us <= 0 or substeps < 1:
            raise ValueError("speed, scan length, and time step must be positive; substeps must be >= 1")
        if cool_us < 0 or history_stride < 1:
            raise ValueError("cool_us must be nonnegative and history_stride must be >= 1")
        if fail_fast_every_steps < 0 or (fail_fast_every_steps and not temperature_diagnostics):
            raise ValueError("fail-fast requires temperature diagnostics and a nonnegative stride")
        from solver_diagnostics import ThermalDiagnostics, ThermalSimulationInvalid, table_coverage

        speed_m_s = speed_mm_s * 1e-3
        scan_duration_s = (scan_length_um * 1e-6) / speed_m_s
        dt_macro_s = dt_us * 1e-6
        dt_sub_s = dt_macro_s / float(substeps)
        diagnostics = ThermalDiagnostics(self, dt_sub_s, substeps) if temperature_diagnostics else None

        n_scan_steps = max(1, int(math.ceil(scan_duration_s / dt_macro_s - 1e-12)))
        n_cooling_steps = int(math.ceil(cool_us * 1e-6 / dt_macro_s - 1e-12))
        n_total_steps = n_scan_steps + n_cooling_steps

        if self.evaporation_enabled:
            wp.launch(clear_evaporation_status_kernel, dim=(self.nx, self.ny),
                      inputs=[self.evaporation_status], device=self.device)

        # A solver instance may be reused; start each run with a clean ledger.
        self.energy_terms.zero_()
        self.lookup_status.zero_()
        self.global_temperature_peak = wp.full(
            shape=1, value=self.material.T_sub, dtype=float, device=self.device
        )

        t_sim = 0.0
        max_T_global = float(self.material.T_sub)

        t0 = time.perf_counter()

        # Re-usable 1D arrays on device to avoid allocation per step
        fx_s_wp = wp.zeros(self.nx, dtype=float, device=self.device)
        fy_s_wp = wp.zeros(self.ny, dtype=float, device=self.device)
        fx_v_wp = wp.zeros(self.nx, dtype=float, device=self.device)
        fy_v_wp = wp.zeros(self.ny, dtype=float, device=self.device)

        if history_callback is not None:
            initial_frame = self.T.numpy()
            max_T_global = max(max_T_global, float(np.max(initial_frame)))
            history_callback(0.0, initial_frame)

        for step in range(n_total_steps):
            if step < n_scan_steps:
                # Midpoint laser position for this macro step
                t_mid = t_sim + 0.5 * dt_macro_s
                bx = self.start_x + speed_m_s * t_mid
                fx_s, fy_s, fx_v, fy_v = self.source.evaluate_1d_profiles(bx, 0.0)
                fx_s_wp = wp.array(fx_s, dtype=float, device=self.device)
                fy_s_wp = wp.array(fy_s, dtype=float, device=self.device)
                fx_v_wp = wp.array(fx_v, dtype=float, device=self.device)
                fy_v_wp = wp.array(fy_v, dtype=float, device=self.device)
                P_vol_step = self.source.volume_target_W
                P_surf_step = self.source.surface_target_W
            else:
                P_vol_step = 0.0
                P_surf_step = 0.0

            # Advance RK2 sub-steps
            for sub in range(substeps):
                # Stage 1: Evaluate RHS at (T, k)
                wp.launch(
                    compute_rhs_kernel,
                    dim=self.shape,
                    inputs=[
                        self.T, self.k_field,
                        fx_v_wp, fy_v_wp, self.depth_w_wp,
                        fx_s_wp, fy_s_wp,
                        P_vol_step,
                        P_surf_step,
                        self.source.moment_per_area_factor,
                        self.dx, self.dy, self.dz,
                        self.material.T_sub, self.material.h_conv,
                        *self.evap_kernel_args, self.evaporation_status,
                        self.nx, self.ny, self.nz,
                        self.rhs1
                    ],
                    device=self.device
                )

                if energy_diagnostics:
                    wp.launch(
                        accumulate_energy_terms_kernel,
                        dim=self.shape,
                        inputs=[
                            self.T, self.k_field,
                            fx_v_wp, fy_v_wp, self.depth_w_wp,
                            fx_s_wp, fy_s_wp,
                            P_vol_step,
                            P_surf_step,
                            self.source.moment_per_area_factor,
                            self.dx, self.dy, self.dz,
                            self.material.T_sub, self.material.h_conv,
                            *self.evap_kernel_args,
                            self.nx, self.ny, self.nz,
                            self.rhs1,
                            0.5 * dt_sub_s,
                            self.energy_terms,
                        ],
                        device=self.device
                    )

                # Predictor: H_pred = H + dt_sub * rhs1
                wp.launch(
                    update_H_and_T_kernel,
                    dim=self.shape,
                    inputs=[
                        self.H, self.rhs1, dt_sub_s,
                        self.H_min, self.inv_dH, self.T_table_wp, self.N_H_minus_1,
                        self.T_k_min, self.inv_dT_k, self.k_table_wp, self.N_k_minus_1,
                        self.H_pred, self.T_pred, self.k_pred, self.lookup_status
                    ],
                    device=self.device
                )

                # Stage 2: Evaluate RHS at (T_pred, k_pred)
                if diagnostics is not None:
                    diagnostics.audit(self.H_pred, self.T_pred, step * substeps + sub, True)
                wp.launch(
                    compute_rhs_kernel,
                    dim=self.shape,
                    inputs=[
                        self.T_pred, self.k_pred,
                        fx_v_wp, fy_v_wp, self.depth_w_wp,
                        fx_s_wp, fy_s_wp,
                        P_vol_step,
                        P_surf_step,
                        self.source.moment_per_area_factor,
                        self.dx, self.dy, self.dz,
                        self.material.T_sub, self.material.h_conv,
                        *self.evap_kernel_args, self.evaporation_status,
                        self.nx, self.ny, self.nz,
                        self.rhs2
                    ],
                    device=self.device
                )

                if energy_diagnostics:
                    wp.launch(
                        accumulate_energy_terms_kernel,
                        dim=self.shape,
                        inputs=[
                            self.T_pred, self.k_pred,
                            fx_v_wp, fy_v_wp, self.depth_w_wp,
                            fx_s_wp, fy_s_wp,
                            P_vol_step,
                            P_surf_step,
                            self.source.moment_per_area_factor,
                            self.dx, self.dy, self.dz,
                            self.material.T_sub, self.material.h_conv,
                            *self.evap_kernel_args,
                            self.nx, self.ny, self.nz,
                            self.rhs2,
                            0.5 * dt_sub_s,
                            self.energy_terms,
                        ],
                        device=self.device
                    )

                # Corrector: H_new = H + 0.5 * dt_sub * (rhs1 + rhs2)
                wp.launch(
                    rk2_final_step_kernel,
                    dim=self.shape,
                    inputs=[
                        self.H, self.rhs1, self.rhs2, dt_sub_s,
                        self.H_min, self.inv_dH, self.T_table_wp, self.N_H_minus_1,
                        self.T_k_min, self.inv_dT_k, self.k_table_wp, self.N_k_minus_1,
                        self.H, self.T, self.k_field, self.lookup_status
                    ],
                    device=self.device
                )

                if diagnostics is not None:
                    diagnostics.audit(self.H, self.T, step * substeps + sub, False)

            if diagnostics is not None:
                diagnostics.surface((fx_s_wp, fy_s_wp, fx_v_wp, fy_v_wp), P_vol_step, P_surf_step,
                                    (step + 1) * substeps - 1)
                if fail_fast_every_steps and (step + 1) % fail_fast_every_steps == 0 and diagnostics.has_error():
                    report = diagnostics.report()
                    report["solve_time_until_rejection_s"] = time.perf_counter() - t0
                    raise ThermalSimulationInvalid("thermal simulation rejected at first validity checkpoint", report)

            # Update section peaks on device
            wp.launch(
                update_global_temperature_peak_kernel,
                dim=self.shape,
                inputs=[self.T, self.global_temperature_peak],
                device=self.device,
            )
            for sec_id, (i_l, i_r, alpha) in enumerate(self.section_indices):
                wp.launch(
                    update_section_peaks_kernel,
                    dim=(self.ny, self.nz),
                    inputs=[
                        self.T, self.k_field,
                        fx_s_wp, fy_s_wp, fx_v_wp, fy_v_wp,
                        P_vol_step,
                        P_surf_step,
                        self.source.moment_per_area_factor,
                        self.dx, self.dy, self.dz,
                        self.material.T_sub, self.material.h_conv,
                        *self.evap_kernel_args,
                        self.nz, i_l, i_r, alpha, sec_id,
                        self.T_peaks, self.T_face_peaks
                    ],
                    device=self.device
                )

            t_sim += dt_macro_s
            if history_callback is not None and (
                (step + 1) % history_stride == 0 or step == n_total_steps - 1
            ):
                frame = self.T.numpy()
                max_T_global = max(max_T_global, float(np.max(frame)))
                history_callback(t_sim, frame)

        wp.synchronize()
        solve_duration = time.perf_counter() - t0
        validity = diagnostics.report() if diagnostics is not None else {
            "numerically_valid": True, "first_violation": None, "first_violation_tracking_enabled": False,
            "table_coverage": table_coverage(self), "physical_temperature_validation_established": False,
        }
        if not validity["numerically_valid"]:
            validity["solve_time_until_rejection_s"] = solve_duration
            raise ThermalSimulationInvalid("thermal simulation invalid: " + validity["first_violation"]["kind"], validity)

        if self.evaporation_enabled and np.any(self.evaporation_status.numpy()):
            validity["numerically_valid"] = False
            raise ThermalSimulationInvalid(
                f"surface energy balance exceeded evaporation card range {self.evap_T_min:g}-{self.evap_T_max:g} K", validity)

        lookup_status_host = int(self.lookup_status.numpy()[0])
        if lookup_status_host:
            validity["numerically_valid"] = False
            raise ThermalSimulationInvalid(
                "enthalpy/conductivity lookup exceeded its tabulated range; "
                "temperature was clamped and the run is invalid", validity
            )

        # Retrieve results
        T_host = self.T.numpy()
        if not np.all(np.isfinite(T_host)):
            validity["numerically_valid"] = False
            raise ThermalSimulationInvalid("nonfinite temperature field", validity)
        final_max_T = float(np.max(T_host))
        max_T_global = max(
            max_T_global, final_max_T, float(self.global_temperature_peak.numpy()[0])
        )
        peaks_host = self.T_peaks.numpy()
        face_peaks_host = self.T_face_peaks.numpy()
        if energy_diagnostics:
            energy_terms_host = np.asarray(self.energy_terms.numpy(), dtype=np.float64)
            stored_energy_J = float(np.sum(self.H.numpy(), dtype=np.float64) * self.dx * self.dy * self.dz)
            rhs_integral_J = float(energy_terms_host[8])
            expected_integral_J = float(energy_terms_host[9])
            energy_report = {
            "domain_scope": "solver_half_domain_raw",
            "full_symmetric_domain_multiplier_if_applicable": 2.0,
            "terms_J": {
                "surface_input": float(energy_terms_host[0]),
                "volume_input": float(energy_terms_host[1]),
                "x_convection_loss": float(energy_terms_host[2]),
                "y_outer_convection_loss": float(energy_terms_host[3]),
                "bottom_conduction_loss": float(energy_terms_host[4]),
                "top_convection_loss": float(energy_terms_host[5]),
                "evaporation_loss": float(energy_terms_host[6]),
                "top_moment_correction": float(energy_terms_host[7]),
                "integrated_rhs_power": rhs_integral_J,
                "integrated_expected_net_power": expected_integral_J,
            },
            "stored_energy_change_J": stored_energy_J,
            "energy_balance_residual_J": stored_energy_J - expected_integral_J,
            "energy_balance_residual_relative": (
                (stored_energy_J - expected_integral_J) / expected_integral_J
                if expected_integral_J != 0.0 else 0.0
            ),
            "rhs_reduction_residual_J": stored_energy_J - rhs_integral_J,
            "rhs_vs_expected_reduction_residual_J": rhs_integral_J - expected_integral_J,
            "net_input_minus_losses_J": (
                energy_terms_host[0] + energy_terms_host[1]
                - energy_terms_host[2] - energy_terms_host[3]
                - energy_terms_host[4] - energy_terms_host[5]
                - energy_terms_host[6]
            ),
                "moment_is_diagnostic_only": True,
            }
        else:
            energy_report = {
                "enabled": False,
                "reason": "disabled_for_fast_solver_path",
            }

        return {
            "solve_time_s": solve_duration,
            "max_T_K": max_T_global,
            "max_cell_T_K": max_T_global,
            "max_surface_T_K": validity.get("max_surface_T_K"),
            "max_section_surface_T_K": float(np.max(face_peaks_host)) if face_peaks_host.size else None,
            "surface_temperature_final": diagnostics.surface_last.numpy() if diagnostics is not None else None,
            "validity": validity,
            "temperature_scope": {"max_T_K": "legacy alias of max_cell_T_K; not surface temperature",
                                  "cell_peak": "cell centers at completed macro steps",
                                  "surface_peak": validity.get("surface_peak_scope", "not tracked; section-only maximum separately reported")},
            "final_max_T_K": final_max_T,
            "T_final": T_host,
            "section_peaks": peaks_host,
            "section_face_peaks": face_peaks_host,
            "n_steps": n_scan_steps,
            "n_total_steps": n_total_steps,
            "n_cooling_steps": n_cooling_steps,
            "cooling_duration_s": n_cooling_steps * dt_macro_s,
            "energy_diagnostics": energy_report,
        }
