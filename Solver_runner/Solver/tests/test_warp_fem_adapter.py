import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_history import ThermalHistoryWriter


def make_history(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame0 = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) + 300.0
    frame1 = frame0 + 50.0
    with ThermalHistoryWriter(path, frame0.shape, (1e-5, 2e-5, 3e-5), {}) as writer:
        writer.write_frame(0.0, frame0)
        writer.write_frame(1e-6, frame1)
    return frame0, frame1


def test_history_contains_exact_grid_bounds_and_spacing(tmp_path):
    path = tmp_path / "history.h5"
    make_history(path)

    with h5py.File(path, "r") as saved:
        assert tuple(saved.attrs["grid_resolution_cells_xyz"]) == (2, 3, 4)
        assert tuple(saved.attrs["cell_size_m_xyz"]) == pytest.approx((1e-5, 2e-5, 3e-5))
        assert tuple(saved.attrs["grid_bounds_lo_m_xyz"]) == pytest.approx((0.0, 0.0, 0.0))
        assert tuple(saved.attrs["grid_bounds_hi_m_xyz"]) == pytest.approx((2e-5, 6e-5, 12e-5))


def test_warp_fem_rejects_aborted_history(tmp_path):
    pytest.importorskip("warp")
    from warp_fem_adapter import WarpFEMThermalHistory

    path = tmp_path / "aborted.h5"
    with ThermalHistoryWriter(path, (1, 1, 1), (1e-5, 1e-5, 1e-5), {}) as writer:
        writer.write_frame(0.0, np.full((1, 1, 1), 300.0))
        writer.mark_aborted("lookup overflow")

    with pytest.raises(ValueError, match="not valid for FEA import"):
        WarpFEMThermalHistory(path)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_warp_fem_dg0_round_trip_streams_cell_values(tmp_path, device):
    wp = pytest.importorskip("warp")
    fem = pytest.importorskip("warp.fem")
    from warp_fem_adapter import WarpFEMThermalHistory

    wp.init()
    if device.startswith("cuda") and not wp.get_cuda_devices():
        pytest.skip("CUDA device is unavailable")
    path = tmp_path / "history.h5"
    frame0, frame1 = make_history(path)
    with WarpFEMThermalHistory(path) as history:
        assert history.times_s.tolist() == pytest.approx([0.0, 1e-6])
        assert history.resolution == (2, 3, 4)
        assert history.bounds_lo_m == pytest.approx((0.0, 0.0, 0.0))
        assert history.bounds_hi_m == pytest.approx((2e-5, 6e-5, 12e-5))

        with wp.ScopedDevice(device):
            geometry, space, field = history.make_dg0_field(0)
            assert np.asarray(field.dof_values.numpy()).reshape(-1) == pytest.approx(
                frame0.reshape(-1, order="C")
            )
            wrong_space = fem.make_polynomial_space(geometry, degree=1, dtype=float)
            wrong_field = wrong_space.make_field()
            with pytest.raises(ValueError, match="degree-zero"):
                history.assign_frame(wrong_field, 0)
        history.assign_frame(field, 1)
        assert np.asarray(field.dof_values.numpy()).reshape(-1) == pytest.approx(
            frame1.reshape(-1, order="C")
        )
