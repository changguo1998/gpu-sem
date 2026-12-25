"""Unit tests for shared mesh generators and new analytical verification examples."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from examples._shared.mesh_gen import create_deformed_hex_mesh, create_rectilinear_hex_mesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, relative_path: str):
    path = PROJECT_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_create_rectilinear_hex_mesh_preserves_edges_and_x_fastest_order():
    x_edges = np.array([0.0, 1.0, 2.5, 5.0])
    y_edges = np.array([0.0, 2.0, 3.5])
    z_edges = np.array([0.0, 0.5, 2.0])
    mesh = create_rectilinear_hex_mesh(x_edges, y_edges, z_edges)
    assert mesh.points.shape == (4 * 3 * 3, 3)
    cells = mesh.cells[0].data
    assert cells.shape == (3 * 2 * 2, 8)
    # First element spans [0, 1] x [0, 2] x [0, 0.5]; second advances in x.
    np.testing.assert_allclose(mesh.points[cells[0], 0].max(), 1.0)
    np.testing.assert_allclose(mesh.points[cells[1], 0].min(), 1.0)
    np.testing.assert_allclose(mesh.points[cells[1], 0].max(), 2.5)
    with pytest.raises(ValueError, match="strictly increasing"):
        create_rectilinear_hex_mesh([0.0, 1.0, 1.0], y_edges, z_edges)


def test_create_deformed_hex_mesh_checks_jacobians_and_periodicity():
    oblique = _load_module("oblique_deformed_run", "examples/verification/oblique-deformed/run.py")
    domain_length_m = 12000.0
    mesh = create_deformed_hex_mesh(
        4,
        4,
        4,
        domain_length_m,
        domain_length_m,
        domain_length_m,
        lambda coords: oblique.periodic_deformation(coords, domain_length_m, alpha=0.035),
    )
    assert mesh.points.shape == (5**3, 3)
    # Folded mesh is rejected.
    with pytest.raises(ValueError, match="non-positive Jacobian"):
        create_deformed_hex_mesh(
            2, 2, 2, 10.0, 10.0, 10.0, lambda coords: coords * np.array([-1.0, 1.0, 1.0])
        )


def test_rayleigh_secular_root_and_free_surface_zero_traction():
    rayleigh = _load_module(
        "free_surface_rayleigh_run", "examples/verification/free-surface-rayleigh/run.py"
    )
    speed = rayleigh.solve_rayleigh_speed(5000.0, 3000.0)
    assert 0.90 * 3000.0 < speed < 0.93 * 3000.0

    surface_coords = np.column_stack(
        [np.linspace(0.0, 4000.0, 20, endpoint=False), np.zeros(20), np.zeros(20)]
    )
    fields = rayleigh.rayleigh_fields(surface_coords, 0.35)
    sxx_max = float(np.max(np.abs(fields["stress"][:, 0])))
    traction_ratio = float(np.max(np.abs(fields["stress"][:, [2, 4, 5]]))) / sxx_max
    assert traction_ratio < 1.0e-12


@pytest.mark.parametrize("incident_mode", ["P", "SV", "SH"])
def test_visco_zoeppritz_satisfies_complex_interface_continuity(incident_mode: str):
    visco = _load_module("visco_interface_run", "examples/verification/visco-interface/run.py")
    omega = 2.0 * np.pi * 1.0
    mu1, lam1, _ = visco.MEDIUM1.complex_moduli(omega)
    mu2, lam2, _ = visco.MEDIUM2.complex_moduli(omega)
    assert mu1.imag < 0.0 and mu2.imag < 0.0
    kp1 = omega * np.sqrt(visco.MEDIUM1.density_kg_m3 / (lam1 + 2.0 * mu1))
    ks1 = omega * np.sqrt(visco.MEDIUM1.density_kg_m3 / mu1)
    kp2 = omega * np.sqrt(visco.MEDIUM2.density_kg_m3 / (lam2 + 2.0 * mu2))
    ks2 = omega * np.sqrt(visco.MEDIUM2.density_kg_m3 / mu2)
    c1_real = float(np.real(omega / (kp1 if incident_mode == "P" else ks1)))
    ky_tangential = (omega / c1_real) * math.sin(math.radians(25.0))

    coeff = visco.solve_visco_zoeppritz(
        visco.MEDIUM1, visco.MEDIUM2, omega, ky_tangential, incident_mode
    )
    assert coeff["kx_inc"].imag > 0.0

    if incident_mode == "SH":
        assert 1.0 + coeff["r_sh"] == pytest.approx(coeff["t_sh"], rel=1.0e-12, abs=1.0e-12)
        t_left = mu1 * coeff["kx_rs"] * (1.0 - coeff["r_sh"])
        t_right = mu2 * coeff["kx_ts"] * coeff["t_sh"]
        assert t_left == pytest.approx(t_right, rel=1.0e-12, abs=1.0e-12)
        return

    k_inc = kp1 if incident_mode == "P" else ks1
    pol_inc = visco._mode_polarization(incident_mode, +1, coeff["kx_inc"], ky_tangential, k_inc)
    pol_rp = visco._mode_polarization("P", -1, coeff["kx_rp"], ky_tangential, kp1)
    pol_rs = visco._mode_polarization("SV", -1, coeff["kx_rs"], ky_tangential, ks1)
    pol_tp = visco._mode_polarization("P", +1, coeff["kx_tp"], ky_tangential, kp2)
    pol_ts = visco._mode_polarization("SV", +1, coeff["kx_ts"], ky_tangential, ks2)

    disp_left = pol_inc + coeff["r_p"] * pol_rp + coeff["r_s"] * pol_rs
    disp_right = coeff["t_p"] * pol_tp + coeff["t_s"] * pol_ts
    np.testing.assert_allclose(disp_left, disp_right, rtol=1.0e-12, atol=1.0e-12)

    t_inc = np.array(visco._traction_x_over_i(mu1, lam1, +coeff["kx_inc"], ky_tangential, pol_inc))
    t_rp = np.array(visco._traction_x_over_i(mu1, lam1, -coeff["kx_rp"], ky_tangential, pol_rp))
    t_rs = np.array(visco._traction_x_over_i(mu1, lam1, -coeff["kx_rs"], ky_tangential, pol_rs))
    t_tp = np.array(visco._traction_x_over_i(mu2, lam2, +coeff["kx_tp"], ky_tangential, pol_tp))
    t_ts = np.array(visco._traction_x_over_i(mu2, lam2, +coeff["kx_ts"], ky_tangential, pol_ts))
    traction_left = t_inc + coeff["r_p"] * t_rp + coeff["r_s"] * t_rs
    traction_right = coeff["t_p"] * t_tp + coeff["t_s"] * t_ts
    np.testing.assert_allclose(traction_left, traction_right, rtol=1.0e-12, atol=1.0e-12)
