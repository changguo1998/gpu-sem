"""Analytical Zoeppritz equation checks and 3D oblique-incidence SEM regression."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from results.elastic.zoeppritz import (
    DEFAULT_MEDIUM1,
    DEFAULT_MEDIUM2,
    DEFAULT_SOLVER,
    INTERFACE_CASES,
    ElasticMedium,
    interface_continuity_residual,
    run_case_mesh,
    solve_zoeppritz,
    verify_zoeppritz_energy_flux,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _cuda_gpu_available() -> bool:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is not None and not visible_devices.strip():
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    completed = subprocess.run([nvidia_smi, "-L"], check=False, capture_output=True, text=True)
    return completed.returncode == 0 and "GPU " in completed.stdout


@pytest.mark.parametrize("incident_mode", ["P", "SV", "SH"])
@pytest.mark.parametrize("angle_deg", [0.0, 15.0, 30.0, 45.0, 60.0])
def test_zoeppritz_continuity_and_energy_conservation(
    incident_mode: str, angle_deg: float
) -> None:
    """Exact Zoeppritz solution satisfies displacement/traction continuity and energy flux."""
    omega_rad_s = 2.0 * math.pi * 2.0
    incident_speed = DEFAULT_MEDIUM1.vp_m_s if incident_mode == "P" else DEFAULT_MEDIUM1.vs_m_s
    ky_tangential = (omega_rad_s / incident_speed) * math.sin(math.radians(angle_deg))

    continuity_err = interface_continuity_residual(
        DEFAULT_MEDIUM1, DEFAULT_MEDIUM2, omega_rad_s, ky_tangential, incident_mode
    )
    energy_err = verify_zoeppritz_energy_flux(
        DEFAULT_MEDIUM1, DEFAULT_MEDIUM2, omega_rad_s, ky_tangential, incident_mode
    )

    assert continuity_err < 1.0e-13
    assert energy_err < 1.0e-13


def test_zoeppritz_normal_incidence_matches_scalar_impedance() -> None:
    """At zero incidence angle, P-SV decouples and matches scalar impedance ratios."""
    omega_rad_s = 2.0 * math.pi * 1.5
    p_coeffs = solve_zoeppritz(DEFAULT_MEDIUM1, DEFAULT_MEDIUM2, omega_rad_s, 0.0, "P")
    s_coeffs = solve_zoeppritz(DEFAULT_MEDIUM1, DEFAULT_MEDIUM2, omega_rad_s, 0.0, "SV")
    sh_coeffs = solve_zoeppritz(DEFAULT_MEDIUM1, DEFAULT_MEDIUM2, omega_rad_s, 0.0, "SH")

    z_p1 = DEFAULT_MEDIUM1.density_kg_m3 * DEFAULT_MEDIUM1.vp_m_s
    z_p2 = DEFAULT_MEDIUM2.density_kg_m3 * DEFAULT_MEDIUM2.vp_m_s
    z_s1 = DEFAULT_MEDIUM1.density_kg_m3 * DEFAULT_MEDIUM1.vs_m_s
    z_s2 = DEFAULT_MEDIUM2.density_kg_m3 * DEFAULT_MEDIUM2.vs_m_s

    expected_r_p = (z_p1 - z_p2) / (z_p1 + z_p2)
    expected_t_p = 2.0 * z_p1 / (z_p1 + z_p2)
    expected_r_s = (z_s1 - z_s2) / (z_s1 + z_s2)
    expected_t_s = 2.0 * z_s1 / (z_s1 + z_s2)

    # Propagation-direction polarization flips sign on reflection for P and SV,
    # so displacement reflection ratios are -r_p and -r_s; SH keeps +z polarization.
    assert abs(-p_coeffs.r_p - expected_r_p) < 1.0e-13
    assert abs(p_coeffs.t_p - expected_t_p) < 1.0e-13
    assert abs(p_coeffs.r_s) < 1.0e-13
    assert abs(p_coeffs.t_s) < 1.0e-13

    assert abs(-s_coeffs.r_s - expected_r_s) < 1.0e-13
    assert abs(s_coeffs.t_s - expected_t_s) < 1.0e-13
    assert abs(s_coeffs.r_p) < 1.0e-13
    assert abs(s_coeffs.t_p) < 1.0e-13

    assert abs(sh_coeffs.r_sh - expected_r_s) < 1.0e-13
    assert abs(sh_coeffs.t_sh - expected_t_s) < 1.0e-13


def test_zoeppritz_postcritical_p_has_evanescent_transmission() -> None:
    """Above critical angle (~53.13 deg), transmitted P is purely evanescent."""
    omega_rad_s = 2.0 * math.pi * 2.0
    ky_tangential = (omega_rad_s / DEFAULT_MEDIUM1.vp_m_s) * math.sin(math.radians(60.0))
    coeffs = solve_zoeppritz(DEFAULT_MEDIUM1, DEFAULT_MEDIUM2, omega_rad_s, ky_tangential, "P")

    assert coeffs.kx_t_p.real == pytest.approx(0.0, abs=1.0e-12)
    assert coeffs.kx_t_p.imag > 0.0
    assert abs(coeffs.r_p.imag) > 1.0e-2
    assert abs(coeffs.r_s.imag) > 1.0e-2
    assert abs(coeffs.t_s.imag) > 1.0e-2


def test_zoeppritz_density_only_jump_reproduces_existing_case() -> None:
    """Equal velocities with 1.5x density jump match R=-0.2, T=0.8 at normal incidence."""
    medium1 = ElasticMedium(vp_m_s=5000.0, vs_m_s=3000.0, density_kg_m3=2500.0)
    medium2 = ElasticMedium(vp_m_s=5000.0, vs_m_s=3000.0, density_kg_m3=3750.0)
    coeffs = solve_zoeppritz(medium1, medium2, 2.0 * math.pi, 0.0, "P")
    # Propagation-direction polarization makes displacement reflection ratio equal -r_p.
    assert -coeffs.r_p == pytest.approx(-0.2, abs=1.0e-13)
    assert coeffs.t_p == pytest.approx(0.8, abs=1.0e-13)


def test_sem_oblique_p_mode_conversion_matches_zoeppritz(tmp_path: Path) -> None:
    """3D CUDA SEM oblique P wave matches Zoeppritz full field and converted P-SV coefficients."""
    if not DEFAULT_SOLVER.is_file():
        pytest.skip(f"DEBUG CUDA solver not built: {DEFAULT_SOLVER}")
    if not _cuda_gpu_available():
        pytest.skip("CUDA GPU is unavailable")

    oblique_p_case = next(case for case in INTERFACE_CASES if case.name == "oblique_p_30deg")
    rows = run_case_mesh(
        oblique_p_case,
        nx_elements=160,
        ny_elements=8,
        solver_path=DEFAULT_SOLVER,
        work_root=tmp_path,
    )
    by_mode = {(int(row["side"]), str(row["mode"])): row for row in rows}

    assert float(by_mode[(-1, "full_field")]["waveform_rel_l2_percent"]) < 1.0
    assert float(by_mode[(1, "full_field")]["waveform_rel_l2_percent"]) < 1.0
    for mode_key in ((-1, "r_p"), (-1, "r_s"), (1, "t_p"), (1, "t_s")):
        assert float(by_mode[mode_key]["coeff_abs_error"]) < 0.02
