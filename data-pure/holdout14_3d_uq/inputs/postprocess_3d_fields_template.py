"""Reusable 3D FVM Post-Processing & Perturbation Table Helper for Codex."""
import numpy as np
import pandas as pd

T_SOLIDUS_K = 1878.15
T_LIQUIDUS_K = 1928.15

def build_m4v2_perturbation_table(inputs_csv: str) -> pd.DataFrame:
    """Generate the 56 (14 cases x 4 params) forward perturbation runs for M4-v2 Jacobian."""
    df = pd.read_csv(inputs_csv)
    m4 = df[df["model"] == "M4v2_residual_e2e_physics_map"].copy().reset_index(drop=True)
    # Relative / absolute finite-difference steps inside physical bounds
    steps = {
        "eta": ("rel", 0.02),       # +2% relative
        "chi": ("abs", 0.02),       # +0.02 absolute
        "H_um": ("rel", 0.03),      # +3% relative
        "kappa_v": ("rel", 0.03),   # +3% relative
    }
    rows = []
    for _, r in m4.iterrows():
        for pname, (mode, dv) in steps.items():
            row = {
                "case_id": r["case_id"],
                "P_W": float(r["P_W"]),
                "V_mm_s": float(r["V_mm_s"]),
                "perturbed_param": pname,
                "eta": float(r["eta"]),
                "chi": float(r["chi"]),
                "H_um": float(r["H_um"]),
                "kappa_v": float(r["kappa_v"]),
            }
            base_val = row[pname]
            delta = base_val * dv if mode == "rel" else dv
            row[pname] = base_val + delta
            row["delta_value"] = delta
            rows.append(row)
    return pd.DataFrame(rows)

def extract_3d_meltpool_metrics(
    T_3d: np.ndarray,
    dx_um: float,
    dy_um: float,
    dz_um: float,
    V_mm_s: float,
    scan_axis: int = 0,
    depth_axis: int = 2,
    T_liq: float = T_LIQUIDUS_K,
    T_sol: float = T_SOLIDUS_K,
) -> dict:
    """
    Extract longitudinal melt-pool length L, L/W, and solidification-front (G, R, Tdot).
    Assumes laser moves along +scan_axis, so solidification tail is on the trailing side.
    """
    assert T_3d.ndim == 3, "T_3d must be a 3D temperature array in Kelvin."
    # Move axes to (x_scan, y_trans, z_depth)
    perm = [scan_axis, [i for i in range(3) if i not in (scan_axis, depth_axis)][0], depth_axis]
    T = np.transpose(T_3d, perm)
    spacings = [dx_um, dy_um, dz_um]
    hx, hy, hz = spacings[perm[0]], spacings[perm[1]], spacings[perm[2]]

    mask_L = T >= T_liq
    mask_S = T >= T_sol
    if not np.any(mask_L):
        return {"L_liq_um": 0.0, "L_sol_um": 0.0, "W_um": 0.0, "D_um": 0.0}

    ix, iy, iz = np.where(mask_L)
    L_liq = (ix.max() - ix.min() + 1) * hx
    W_liq = (iy.max() - iy.min() + 1) * hy
    D_liq = (iz.max() - iz.min() + 1) * hz

    ix_s = np.where(mask_S)[0]
    L_sol = (ix_s.max() - ix_s.min() + 1) * hx if len(ix_s) > 0 else L_liq

    # Spatial gradients in K/m (convert um -> m via 1e-6)
    dTdx, dTdy, dTdz = np.gradient(T, hx * 1e-6, hy * 1e-6, hz * 1e-6)
    G_3d = np.sqrt(dTdx**2 + dTdy**2 + dTdz**2)

    # Identify solidification tail: near T_liq (+/- 60 K) on trailing side, with boundary-cell fallback
    peak_ix = int(np.unravel_index(np.argmax(T), T.shape)[0])
    x_grid = np.arange(T.shape[0])[:, None, None]
    tail_mask = (np.abs(T - T_liq) <= 60.0) & (x_grid < peak_ix) & (G_3d > 1e3)
    if not np.any(tail_mask):
        # Guaranteed liquid-solid interface cells on trailing side
        bnd = mask_L.copy()
        bnd[1:, :, :] &= (~mask_L[:-1, :, :] | ~mask_L[1:, :, :])
        tail_mask = bnd & (x_grid <= peak_ix) & (G_3d > 1e3)
    if not np.any(tail_mask):
        tail_mask = mask_L & (G_3d > 1e3)

    V_ms = float(V_mm_s) * 1e-3
    G_tail = G_3d[tail_mask]
    R_tail = V_ms * np.abs(dTdx[tail_mask]) / G_tail
    Tdot_tail = G_tail * R_tail

    return {
        "L_liq_um": float(L_liq),
        "L_sol_um": float(L_sol),
        "W_3d_um": float(W_liq),
        "D_3d_um": float(D_liq),
        "L_over_W": float(L_liq / max(W_liq, 1e-6)),
        "G_median_K_m": float(np.median(G_tail)),
        "G_p10_K_m": float(np.percentile(G_tail, 10)),
        "G_p90_K_m": float(np.percentile(G_tail, 90)),
        "R_median_m_s": float(np.median(R_tail)),
        "Tdot_median_K_s": float(np.median(Tdot_tail)),
        "Tdot_p10_K_s": float(np.percentile(Tdot_tail, 10)),
        "Tdot_p90_K_s": float(np.percentile(Tdot_tail, 90)),
    }
