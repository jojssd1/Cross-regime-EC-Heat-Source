"""
Stage 3 Double-Channel Structured Heat Source for LPBF.
Implements:
  - Surface channel: 2D Gaussian face power q_surf(x, y) [W/m^2]
  - Volume channel: Lateral Gaussian * truncated exponential decay q_vol(x, y, z) [W/m^3]
  - Top half-cell first moment correction C_moment(x, y) [W/m^2]
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from scipy.special import erf
import numpy as np


class Stage3HeatSource:
    def __init__(self, power_w: float, config_path: str | Path | dict,
                 dx: float, dy: float, dz: float, nx: int, ny: int, nz: int):
        self.power_w = float(power_w)
        if isinstance(config_path, dict):
            cfg = config_path
        else:
            config_path = Path(config_path)
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            
        pred = cfg.get("predicted_at_this_case", {})
        lc = cfg.get("linear_coefficients", {})
        fp = cfg.get("fixed_params", {})
        
        self.eta = float(pred.get("eta", lc.get("eta_intercept", 0.7)))
        self.chi = float(pred.get("chi", lc.get("chi_intercept", 0.1)))
        self.r_surface_m = float(pred.get("r_surface_um", lc.get("r_surface_intercept_um", 30.0))) * 1e-6
        self.ell_m = float(fp.get("ell_um", pred.get("ell_um", 60.0))) * 1e-6
        self.a_x_m = float(fp.get("a_x_um", 40.0)) * 1e-6
        self.a_y_m = float(fp.get("a_y_um", 80.0)) * 1e-6
        self.H_m = float(fp.get("depth_um", 300.0)) * 1e-6
        
        self.dx, self.dy, self.dz = float(dx), float(dy), float(dz)
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.lx = self.nx * self.dx
        self.ly = self.ny * self.dy
        self.lz = self.nz * self.dz
        
        # Channel powers: In NativeStructuredSource, chi is the surface share!
        self.P_abs = self.eta * self.power_w
        self.surface_target_W = self.chi * self.P_abs
        self.volume_target_W = (1.0 - self.chi) * self.P_abs
        
        # Grid edges
        self.x_edges = np.arange(self.nx + 1, dtype=np.float64) * self.dx
        self.y_edges = np.arange(self.ny + 1, dtype=np.float64) * self.dy
        self.z_edges = np.arange(self.nz + 1, dtype=np.float64) * self.dz
        
        # Precompute depth profile weights on grid cells: d_z[k]
        # In grid: z_edges[k] to z_edges[k+1]. Depth measured from surface lz:
        # d0 = lz - z_edges[k+1], d1 = lz - z_edges[k]
        d0 = np.maximum(self.lz - self.z_edges[1:], 0.0)
        d1 = np.minimum(self.lz - self.z_edges[:-1], self.H_m)
        norm = self.ell_m * (-math.expm1(-self.H_m / self.ell_m))
        self.depth_weights = np.where(
            d1 > d0,
            self.ell_m * (np.exp(-d0 / self.ell_m) - np.exp(-d1 / self.ell_m)) / norm,
            0.0
        )
        
        # Precompute top half-cell terms
        delta = 0.5 * self.dz
        s0 = 0.0
        s1 = min(delta, self.H_m)
        u0, u1 = s0 / self.ell_m, s1 / self.ell_m
        width = u1 - u0
        decay = math.exp(-u0)
        one_minus = -math.expm1(-width)
        half_mass = self.ell_m * decay * one_minus / norm
        first_moment = (self.ell_m ** 2 * decay * ((u0 + 1.0) * one_minus - width * math.exp(-width))) / norm
        moment_m = delta * half_mass - first_moment
        
        self.half_cell_mass = half_mass
        self.moment_per_area_factor = moment_m / (delta * (self.dx * self.dy))

    def evaluate_1d_profiles(self, bx: float, by: float = 0.0):
        """
        Evaluate separable 1D lateral integrated fractions.
        Returns fx_s, fy_s (surface) and fx_v, fy_v (volume).
        """
        # Surface lateral
        s_s = math.sqrt(2.0) / self.r_surface_m
        fx_s = 0.5 * (erf(s_s * (self.x_edges[1:] - bx)) - erf(s_s * (self.x_edges[:-1] - bx)))
        fy_s = 0.5 * (erf(s_s * (self.y_edges[1:] - by)) - erf(s_s * (self.y_edges[:-1] - by)))
        
        # Volume lateral
        s_vx = math.sqrt(2.0) / self.a_x_m
        s_vy = math.sqrt(2.0) / self.a_y_m
        fx_v = 0.5 * (erf(s_vx * (self.x_edges[1:] - bx)) - erf(s_vx * (self.x_edges[:-1] - bx)))
        fy_v = 0.5 * (erf(s_vy * (self.y_edges[1:] - by)) - erf(s_vy * (self.y_edges[:-1] - by)))
        
        return (fx_s.astype(np.float32), fy_s.astype(np.float32),
                fx_v.astype(np.float32), fy_v.astype(np.float32))
