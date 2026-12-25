"""Unit tests for the seven scientific correctness verification case modules."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(module_name: str, relative_path: str):
    path = PROJECT_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_surface_lamb_vectorized_matches_scalar_and_reflection_window():
    lamb = _load_module("surface_lamb_unit", "examples/verification/surface-lamb/run.py")
    max_diff = lamb.verify_vectorized_integrator()
    assert max_diff < 1.0e-12
    assert lamb.earliest_boundary_reflection_s() > 2.7


def test_layered_surface_waves_dispersion_roots_and_bc_residuals():
    layered = _load_module("layered_sw_unit", "examples/verification/layered-surface-waves/run.py")
    for frequency_hz in (0.5, 1.0):
        love = layered.solve_love_mode(frequency_hz)
        assert layered.VS_1 < love["phase_speed"] < layered.VS_2
        assert 0.0 < love["q_val"] * layered.INTERFACE_Z_M < 0.5 * np.pi
        assert love["bc_residual"] < 1.0e-12

        rayleigh = layered.solve_rayleigh_mode(frequency_hz)
        assert rayleigh["bc_residual"] < 1.0e-10
        assert rayleigh["nu2"] > 0.0 and rayleigh["gam2"] > 0.0

    # Branch-point basis remains smooth across alpha_sq == 0.
    assert np.isclose(layered._c_basis(0.0, 1000.0), 1.0)
    assert np.isclose(layered._s_basis(0.0, 1000.0), 1000.0)
    assert np.isclose(layered._c_basis(1.0e-20, 500.0), 1.0, atol=1.0e-12)
    assert np.isclose(layered._s_basis(-1.0e-20, 500.0), 500.0, atol=1.0e-10)
    # Pole-free 6x6 determinant is finite at c = sqrt(2) * VS_1.
    det_at_pole = layered._rayleigh_6x6_det(np.sqrt(2.0) * layered.VS_1, 2.0 * np.pi * 0.6)
    assert np.isfinite(det_at_pole)


def test_reciprocity_ricker_peak_and_symmetry():
    reciprocity = _load_module("reciprocity_unit", "examples/verification/reciprocity/run.py")
    time_s = np.linspace(0.0, 1.0, 2001)
    wavelet = reciprocity.ricker_wavelet(time_s, f0_hz=5.0, t0_s=0.3, amplitude_n=1.0)
    assert np.isclose(wavelet[600], 1.0, rtol=1.0e-15)
    assert abs(wavelet[0]) < 1.0e-8
