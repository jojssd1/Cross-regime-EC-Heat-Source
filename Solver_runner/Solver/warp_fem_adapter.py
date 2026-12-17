"""Stream FVM thermal-history frames into a matching Warp FEM DG0 field."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import warp as wp
import warp.fem as fem


@fem.integrand
def _read_cell_temperature(s: fem.Sample, frame: wp.array(dtype=float)):
    return frame[s.element_index]


class WarpFEMThermalHistory:
    """Read HDF5 frames as piecewise-constant temperatures on a matching Grid3D.

    The returned Warp FEM field is discontinuous degree zero (DG0), preserving
    the FVM cell-centered values without nodal smoothing or reconstruction.
    Coordinates and lengths are in meters, matching the solver export.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")
        attrs = self._file.attrs
        if attrs.get("format") != "eq_heat_meltpool_thermal_history_v1":
            self.close()
            raise ValueError("unsupported thermal-history HDF5 format")
        status = attrs.get("status", "complete")
        if isinstance(status, bytes):
            status = status.decode("utf-8", errors="replace")
        if status != "complete" or not bool(attrs.get("valid", True)):
            self.close()
            reason = attrs.get("abort_reason", "thermal history producer did not complete")
            if isinstance(reason, bytes):
                reason = reason.decode("utf-8", errors="replace")
            raise ValueError(f"thermal history is not valid for FEA import (status={status}): {reason}")
        if attrs.get("field_location") != "cell_centered" or attrs.get("axis_order") != "time,x,y,z":
            self.close()
            raise ValueError("expected cell-centered temperature data with axis order (time,x,y,z)")
        if attrs.get("length_unit") != "m" or attrs.get("temperature_unit") != "K":
            self.close()
            raise ValueError("Warp FEM adapter requires length_unit=m and temperature_unit=K")

        self._times = self._file["time_s"]
        self._temperature = self._file["temperature_K"]
        self.resolution = tuple(int(v) for v in self._temperature.shape[1:])
        if len(self.resolution) != 3 or any(v < 1 for v in self.resolution):
            self.close()
            raise ValueError("temperature_K must have shape (time,nx,ny,nz)")
        centers = [
            np.asarray(self._file[f"{axis}_cell_center_m"], dtype=np.float64)
            for axis in ("x", "y", "z")
        ]
        if any(len(c) != n or np.any(~np.isfinite(c)) for c, n in zip(centers, self.resolution)):
            self.close()
            raise ValueError("cell-center coordinate arrays do not match temperature_K")

        saved_spacing = attrs.get("cell_size_m_xyz")
        if saved_spacing is not None:
            self.cell_size_m = tuple(float(v) for v in saved_spacing)
        else:
            self.cell_size_m = tuple(
                float(np.diff(c)[0]) if len(c) > 1 else float("nan") for c in centers
            )
        if any(not np.isfinite(v) or v <= 0.0 for v in self.cell_size_m):
            self.close()
            raise ValueError("uniform cell spacing metadata is required for singleton axes")
        for c, step in zip(centers, self.cell_size_m):
            if len(c) > 1 and not np.allclose(np.diff(c), step, rtol=1e-6, atol=1e-12):
                self.close()
                raise ValueError("Warp FEM Grid3D import requires uniformly spaced cell centers")

        self.bounds_lo_m = tuple(float(c[0] - 0.5 * step) for c, step in zip(centers, self.cell_size_m))
        self.bounds_hi_m = tuple(
            float(c[-1] + 0.5 * step) for c, step in zip(centers, self.cell_size_m)
        )
        if len(self._times) != self._temperature.shape[0]:
            self.close()
            raise ValueError("time_s length does not match temperature frame count")

    @property
    def times_s(self) -> np.ndarray:
        return np.asarray(self._times, dtype=np.float64)

    @property
    def frame_count(self) -> int:
        return int(self._temperature.shape[0])

    def make_dg0_field(self, frame_index: int = 0, device: str | None = None):
        """Build the matching Warp FEM Grid3D and populate one DG0 temperature field."""
        if self.frame_count == 0:
            raise ValueError("thermal history contains no frames")
        if device is None:
            return self._make_dg0_field(frame_index)
        with wp.ScopedDevice(device):
            return self._make_dg0_field(frame_index)

    def _make_dg0_field(self, frame_index: int):
        geometry = fem.Grid3D(
            res=wp.vec3i(*self.resolution),
            bounds_lo=wp.vec3(*self.bounds_lo_m),
            bounds_hi=wp.vec3(*self.bounds_hi_m),
        )
        space = fem.make_polynomial_space(
            geometry, degree=0, dtype=float, discontinuous=True
        )
        field = space.make_field()
        self.assign_frame(field, frame_index)
        return geometry, space, field

    def assign_frame(self, field, frame_index: int):
        """Replace a DG0 field's values with one streamed HDF5 frame."""
        space = getattr(field, "space", None)
        geometry = getattr(space, "geometry", None)
        if (space is None or getattr(space, "degree", None) != 0
                or geometry is None or type(geometry).__name__ != "Grid3D"):
            raise ValueError("destination must be a degree-zero field on a Warp FEM Grid3D")
        actual_resolution = tuple(int(v) for v in geometry.res)
        actual_lo = tuple(float(v) for v in geometry.bounds_lo)
        actual_hi = tuple(float(v) for v in geometry.bounds_hi)
        if (actual_resolution != self.resolution
                or not np.allclose(actual_lo, self.bounds_lo_m, rtol=1e-6, atol=1e-12)
                or not np.allclose(actual_hi, self.bounds_hi_m, rtol=1e-6, atol=1e-12)):
            raise ValueError("destination Grid3D resolution and bounds must match the HDF5 history")
        if int(np.prod(field.dof_values.shape)) != int(np.prod(self.resolution)):
            raise ValueError("destination degree-zero field must have one degree of freedom per cell")
        index = int(frame_index)
        if index < 0 or index >= self.frame_count:
            raise IndexError(f"frame index {index} is outside [0, {self.frame_count})")
        frame = np.asarray(self._temperature[index], dtype=np.float32)
        if frame.shape != self.resolution or np.any(~np.isfinite(frame)):
            raise ValueError("thermal frame is malformed or contains non-finite temperatures")
        flat = np.ascontiguousarray(frame.reshape(-1, order="C"))
        with wp.ScopedDevice(field.dof_values.device):
            frame_wp = wp.array(flat, dtype=wp.float32, device=field.dof_values.device)
            fem.interpolate(_read_cell_temperature, dest=field, values={"frame": frame_wp})
        return field

    def close(self) -> None:
        if getattr(self, "_file", None) is not None and self._file:
            self._file.close()

    def __enter__(self) -> "WarpFEMThermalHistory":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
