"""Exact Zoeppritz coefficients and 3D SEM oblique-incidence validation.

Launches narrow-band Gaussian oblique wave packets across a planar elastic
interface with both velocity and density jumps via ``sem_solver_elastic_cuda
--resume`` (zero STF, periodic in y and z, exact one-sided material properties
on the aligned interface), then compares the final SEM wavefield against the
exact spectral Zoeppritz solution and extracts reflection/transmission/conversion
coefficients by mass-weighted projection.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from preprocess.gll_geometry import gll_quadrature_points, gll_weights

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent


def resolve_solver(binary_name: str = "sem_solver_elastic_cuda") -> Path:
    """Resolve the solver binary honoring SEM_BIN_DIR, then bin/, then bin-debug/."""
    candidates: list[Path] = []
    bin_dir_env = os.environ.get("SEM_BIN_DIR")
    if bin_dir_env:
        candidates.append(Path(bin_dir_env) / binary_name)
    candidates.append(PROJECT_ROOT / "bin" / binary_name)
    candidates.append(PROJECT_ROOT / "bin-debug" / binary_name)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return PROJECT_ROOT / "bin" / binary_name


DEFAULT_SOLVER = resolve_solver()


@dataclass(frozen=True)
class ElasticMedium:
    """Isotropic linear elastic medium parameters."""

    vp_m_s: float
    vs_m_s: float
    density_kg_m3: float

    @property
    def mu_pa(self) -> float:
        return self.density_kg_m3 * self.vs_m_s**2

    @property
    def lambda_pa(self) -> float:
        return self.density_kg_m3 * self.vp_m_s**2 - 2.0 * self.mu_pa


@dataclass(frozen=True)
class ZoeppritzCoefficients:
    """Complex scattering coefficients for a plane wave incident from Medium 1."""

    incident_mode: str
    kx_inc: complex
    kx_r_p: complex
    kx_r_s: complex
    kx_t_p: complex
    kx_t_s: complex
    r_p: complex
    r_s: complex
    t_p: complex
    t_s: complex
    r_sh: complex
    t_sh: complex


@dataclass(frozen=True)
class ObliqueCaseConfig:
    """Configuration for one oblique wave-packet Zoeppritz test case."""

    name: str
    incident_mode: str
    angle_deg: float
    wavelength_m: float
    domain_lx_m: float
    domain_ly_m: float
    packet_center_x_m: float
    bandwidth_fraction: float
    final_time_s: float
    solver_dt_s: float
    meshes: tuple[tuple[int, int], ...]
    medium1: ElasticMedium
    medium2: ElasticMedium


DEFAULT_MEDIUM1 = ElasticMedium(vp_m_s=4000.0, vs_m_s=2400.0, density_kg_m3=2500.0)
DEFAULT_MEDIUM2 = ElasticMedium(vp_m_s=5000.0, vs_m_s=3000.0, density_kg_m3=2700.0)

INTERFACE_CASES: tuple[ObliqueCaseConfig, ...] = (
    ObliqueCaseConfig(
        name="oblique_p_30deg",
        incident_mode="P",
        angle_deg=30.0,
        wavelength_m=2000.0,
        domain_lx_m=100000.0,
        domain_ly_m=4000.0,
        packet_center_x_m=28000.0,
        bandwidth_fraction=0.11,
        final_time_s=13.0,
        solver_dt_s=0.00125,
        meshes=((128, 5), (160, 6), (240, 10)),
        medium1=DEFAULT_MEDIUM1,
        medium2=DEFAULT_MEDIUM2,
    ),
    ObliqueCaseConfig(
        name="oblique_sv_20deg",
        incident_mode="SV",
        angle_deg=20.0,
        wavelength_m=1500.0,
        domain_lx_m=80000.0,
        domain_ly_m=1500.0 / math.sin(math.radians(20.0)),
        packet_center_x_m=26000.0,
        bandwidth_fraction=0.12,
        final_time_s=11.5,
        solver_dt_s=0.00125,
        meshes=((128, 7), (160, 9), (240, 13)),
        medium1=DEFAULT_MEDIUM1,
        medium2=DEFAULT_MEDIUM2,
    ),
    ObliqueCaseConfig(
        name="oblique_sh_30deg",
        incident_mode="SH",
        angle_deg=30.0,
        wavelength_m=1500.0,
        domain_lx_m=64000.0,
        domain_ly_m=3000.0,
        packet_center_x_m=20000.0,
        bandwidth_fraction=0.16,
        final_time_s=11.5,
        solver_dt_s=0.00125,
        meshes=((104, 5), (128, 6), (192, 9)),
        medium1=DEFAULT_MEDIUM1,
        medium2=DEFAULT_MEDIUM2,
    ),
    ObliqueCaseConfig(
        name="postcritical_p_65deg",
        incident_mode="P",
        angle_deg=65.0,
        wavelength_m=1000.0,
        domain_lx_m=100000.0,
        domain_ly_m=1000.0 / math.sin(math.radians(65.0)),
        packet_center_x_m=26000.0,
        bandwidth_fraction=0.10,
        final_time_s=14.2,
        solver_dt_s=0.0004,
        meshes=((200, 2), (280, 3), (400, 5)),
        medium1=DEFAULT_MEDIUM1,
        medium2=DEFAULT_MEDIUM2,
    ),
)

UNIFORM_SANITY_CASE = ObliqueCaseConfig(
    name="uniform_p_30deg",
    incident_mode="P",
    angle_deg=30.0,
    wavelength_m=2000.0,
    domain_lx_m=80000.0,
    domain_ly_m=4000.0,
    packet_center_x_m=25000.0,
    bandwidth_fraction=0.16,
    final_time_s=8.6,
    solver_dt_s=0.00125,
    meshes=((160, 8),),
    medium1=DEFAULT_MEDIUM1,
    medium2=DEFAULT_MEDIUM1,
)


def _principal_wavenumber(k_normal_squared: complex | float) -> complex:
    """Return principal square root with Re >= 0, Im >= 0 for exp(i(kx*x - omega*t))."""
    root = complex(np.sqrt(complex(k_normal_squared)))
    if root.imag < 0.0 or (root.imag == 0.0 and root.real < 0.0):
        root = -root
    return root


def _mode_polarization(
    mode: str,
    direction_sign: int,
    kx_normal: complex,
    ky_tangential: float,
    wavenumber_total: float,
) -> npt.NDArray[np.complex128]:
    """Return unit complex polarization vector in (x, y, z) coordinates."""
    signed_kx = direction_sign * kx_normal
    if mode == "P":
        return np.array([signed_kx / wavenumber_total, ky_tangential / wavenumber_total, 0.0])
    if mode == "SV":
        return np.array([-ky_tangential / wavenumber_total, signed_kx / wavenumber_total, 0.0])
    if mode == "SH":
        return np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    raise ValueError(f"Unsupported wave mode: {mode}")


def _traction_vector_x(
    medium: ElasticMedium,
    signed_kx: complex,
    ky_tangential: float,
    polarization: npt.NDArray[np.complex128],
) -> tuple[complex, complex]:
    """Return (sigma_xx, sigma_xy) / i for displacement p * exp(i(kx*x + ky*y - omega*t))."""
    mu_pa = medium.mu_pa
    lambda_pa = medium.lambda_pa
    sigma_xx_over_i = (lambda_pa + 2.0 * mu_pa) * signed_kx * polarization[0] + (
        lambda_pa * ky_tangential * polarization[1]
    )
    sigma_xy_over_i = mu_pa * (ky_tangential * polarization[0] + signed_kx * polarization[1])
    return complex(sigma_xx_over_i), complex(sigma_xy_over_i)


def solve_zoeppritz(
    medium1: ElasticMedium,
    medium2: ElasticMedium,
    omega_rad_s: float,
    ky_tangential: float,
    incident_mode: str,
) -> ZoeppritzCoefficients:
    """Solve exact Zoeppritz boundary continuity at x = x_interface."""
    k_p1 = omega_rad_s / medium1.vp_m_s
    k_s1 = omega_rad_s / medium1.vs_m_s
    k_p2 = omega_rad_s / medium2.vp_m_s
    k_s2 = omega_rad_s / medium2.vs_m_s

    kx_p1 = _principal_wavenumber(k_p1**2 - ky_tangential**2)
    kx_s1 = _principal_wavenumber(k_s1**2 - ky_tangential**2)
    kx_p2 = _principal_wavenumber(k_p2**2 - ky_tangential**2)
    kx_s2 = _principal_wavenumber(k_s2**2 - ky_tangential**2)

    mu1_kx = medium1.mu_pa * kx_s1
    mu2_kx = medium2.mu_pa * kx_s2
    r_sh = (mu1_kx - mu2_kx) / (mu1_kx + mu2_kx)
    t_sh = 2.0 * mu1_kx / (mu1_kx + mu2_kx)

    if incident_mode == "SH":
        return ZoeppritzCoefficients(
            incident_mode=incident_mode,
            kx_inc=kx_s1,
            kx_r_p=kx_p1,
            kx_r_s=kx_s1,
            kx_t_p=kx_p2,
            kx_t_s=kx_s2,
            r_p=0.0j,
            r_s=0.0j,
            t_p=0.0j,
            t_s=0.0j,
            r_sh=complex(r_sh),
            t_sh=complex(t_sh),
        )

    pol_rp = _mode_polarization("P", -1, kx_p1, ky_tangential, k_p1)
    pol_rs = _mode_polarization("SV", -1, kx_s1, ky_tangential, k_s1)
    pol_tp = _mode_polarization("P", +1, kx_p2, ky_tangential, k_p2)
    pol_ts = _mode_polarization("SV", +1, kx_s2, ky_tangential, k_s2)

    sxx_rp, sxy_rp = _traction_vector_x(medium1, -kx_p1, ky_tangential, pol_rp)
    sxx_rs, sxy_rs = _traction_vector_x(medium1, -kx_s1, ky_tangential, pol_rs)
    sxx_tp, sxy_tp = _traction_vector_x(medium2, +kx_p2, ky_tangential, pol_tp)
    sxx_ts, sxy_ts = _traction_vector_x(medium2, +kx_s2, ky_tangential, pol_ts)

    # Continuity: u_inc + r_p*u_rp + r_s*u_rs = t_p*u_tp + t_s*u_ts (and tractions)
    matrix = np.array(
        [
            [pol_rp[0], pol_rs[0], -pol_tp[0], -pol_ts[0]],
            [pol_rp[1], pol_rs[1], -pol_tp[1], -pol_ts[1]],
            [sxx_rp, sxx_rs, -sxx_tp, -sxx_ts],
            [sxy_rp, sxy_rs, -sxy_tp, -sxy_ts],
        ],
        dtype=np.complex128,
    )

    if incident_mode == "P":
        kx_inc = kx_p1
        pol_inc = _mode_polarization("P", +1, kx_p1, ky_tangential, k_p1)
    elif incident_mode == "SV":
        kx_inc = kx_s1
        pol_inc = _mode_polarization("SV", +1, kx_s1, ky_tangential, k_s1)
    else:
        raise ValueError(f"Unsupported incident mode: {incident_mode}")

    sxx_inc, sxy_inc = _traction_vector_x(medium1, +kx_inc, ky_tangential, pol_inc)
    rhs = -np.array([pol_inc[0], pol_inc[1], sxx_inc, sxy_inc], dtype=np.complex128)
    r_p, r_s, t_p, t_s = np.linalg.solve(matrix, rhs)

    return ZoeppritzCoefficients(
        incident_mode=incident_mode,
        kx_inc=kx_inc,
        kx_r_p=kx_p1,
        kx_r_s=kx_s1,
        kx_t_p=kx_p2,
        kx_t_s=kx_s2,
        r_p=complex(r_p),
        r_s=complex(r_s),
        t_p=complex(t_p),
        t_s=complex(t_s),
        r_sh=0.0j,
        t_sh=0.0j,
    )


def interface_continuity_residual(
    medium1: ElasticMedium,
    medium2: ElasticMedium,
    omega_rad_s: float,
    ky_tangential: float,
    incident_mode: str,
) -> float:
    """Return max relative residual of (u_x, u_y, u_z, sigma_xx, sigma_xy, sigma_xz) continuity."""
    coeffs = solve_zoeppritz(medium1, medium2, omega_rad_s, ky_tangential, incident_mode)
    if incident_mode == "SH":
        displacement_left = 1.0 + coeffs.r_sh
        displacement_right = coeffs.t_sh
        sxz_left = medium1.mu_pa * coeffs.kx_inc * (1.0 - coeffs.r_sh)
        sxz_right = medium2.mu_pa * coeffs.kx_t_s * coeffs.t_sh
        return float(
            max(
                abs(displacement_left - displacement_right) / max(1.0, abs(displacement_right)),
                abs(sxz_left - sxz_right) / max(abs(sxz_left), abs(sxz_right)),
            )
        )

    k_p1, k_s1 = omega_rad_s / medium1.vp_m_s, omega_rad_s / medium1.vs_m_s
    k_p2, k_s2 = omega_rad_s / medium2.vp_m_s, omega_rad_s / medium2.vs_m_s
    k_inc = k_p1 if incident_mode == "P" else k_s1
    pol_inc = _mode_polarization(incident_mode, +1, coeffs.kx_inc, ky_tangential, k_inc)
    pol_rp = _mode_polarization("P", -1, coeffs.kx_r_p, ky_tangential, k_p1)
    pol_rs = _mode_polarization("SV", -1, coeffs.kx_r_s, ky_tangential, k_s1)
    pol_tp = _mode_polarization("P", +1, coeffs.kx_t_p, ky_tangential, k_p2)
    pol_ts = _mode_polarization("SV", +1, coeffs.kx_t_s, ky_tangential, k_s2)

    displacement_left = pol_inc + coeffs.r_p * pol_rp + coeffs.r_s * pol_rs
    displacement_right = coeffs.t_p * pol_tp + coeffs.t_s * pol_ts

    t_inc = np.array(_traction_vector_x(medium1, +coeffs.kx_inc, ky_tangential, pol_inc))
    t_rp = np.array(_traction_vector_x(medium1, -coeffs.kx_r_p, ky_tangential, pol_rp))
    t_rs = np.array(_traction_vector_x(medium1, -coeffs.kx_r_s, ky_tangential, pol_rs))
    t_tp = np.array(_traction_vector_x(medium2, +coeffs.kx_t_p, ky_tangential, pol_tp))
    t_ts = np.array(_traction_vector_x(medium2, +coeffs.kx_t_s, ky_tangential, pol_ts))

    traction_left = t_inc + coeffs.r_p * t_rp + coeffs.r_s * t_rs
    traction_right = coeffs.t_p * t_tp + coeffs.t_s * t_ts

    disp_err = np.linalg.norm(displacement_left - displacement_right) / max(
        1.0, float(np.linalg.norm(displacement_right))
    )
    traction_err = np.linalg.norm(traction_left - traction_right) / max(
        float(np.linalg.norm(traction_left)), float(np.linalg.norm(traction_right))
    )
    return float(max(disp_err, traction_err))


def verify_zoeppritz_energy_flux(
    medium1: ElasticMedium,
    medium2: ElasticMedium,
    omega_rad_s: float,
    ky_tangential: float,
    incident_mode: str,
) -> float:
    """Return |sum(outgoing x-energy flux) / incident x-energy flux - 1|."""
    coeffs = solve_zoeppritz(medium1, medium2, omega_rad_s, ky_tangential, incident_mode)

    def mode_flux(
        medium: ElasticMedium,
        mode: str,
        direction_sign: int,
        kx_normal: complex,
        amplitude: complex,
    ) -> float:
        speed = medium.vp_m_s if mode == "P" else medium.vs_m_s
        wavenumber = omega_rad_s / speed
        pol = _mode_polarization(mode, direction_sign, kx_normal, ky_tangential, wavenumber)
        if mode == "SH":
            sxx, sxy, sxz = 0.0j, 0.0j, medium.mu_pa * direction_sign * kx_normal * pol[2]
        else:
            sxx, sxy = _traction_vector_x(medium, direction_sign * kx_normal, ky_tangential, pol)
            sxz = 0.0j
        traction = np.array([sxx, sxy, sxz], dtype=np.complex128)
        # Time-averaged x-flux: -0.5 * Re(sigma_xj * v_j*) = 0.5 * omega * Re(sum (sigma/i) * p*)
        flux = 0.5 * omega_rad_s * float(np.real(np.sum(traction * np.conj(pol))))
        return float(abs(amplitude) ** 2 * direction_sign * flux)

    flux_in = mode_flux(medium1, incident_mode, +1, coeffs.kx_inc, 1.0)
    if flux_in <= 0.0:
        raise ValueError("Incident wave is evanescent; x-energy flux is zero")

    if incident_mode == "SH":
        flux_out = mode_flux(medium1, "SH", -1, coeffs.kx_r_s, coeffs.r_sh) + mode_flux(
            medium2, "SH", +1, coeffs.kx_t_s, coeffs.t_sh
        )
    else:
        flux_out = (
            mode_flux(medium1, "P", -1, coeffs.kx_r_p, coeffs.r_p)
            + mode_flux(medium1, "SV", -1, coeffs.kx_r_s, coeffs.r_s)
            + mode_flux(medium2, "P", +1, coeffs.kx_t_p, coeffs.t_p)
            + mode_flux(medium2, "SV", +1, coeffs.kx_t_s, coeffs.t_s)
        )
    return float(abs(flux_out / flux_in - 1.0))


def _incident_speed(case: ObliqueCaseConfig) -> float:
    return case.medium1.vp_m_s if case.incident_mode == "P" else case.medium1.vs_m_s


def _build_spectral_modes(case: ObliqueCaseConfig) -> tuple[npt.NDArray[np.float64], ...]:
    """Build discrete Gaussian kx spectrum and Zoeppritz mode quantities."""
    angle_rad = math.radians(case.angle_deg)
    ky_tangential = 2.0 * math.pi / case.domain_ly_m
    kx_carrier = 2.0 * math.pi / case.wavelength_m * math.cos(angle_rad)
    # Match exact discrete ky so carrier wavenumber satisfies k0 * sin(theta) = ky.
    if abs(ky_tangential - 2.0 * math.pi / case.wavelength_m * math.sin(angle_rad)) > 1.0e-9:
        raise ValueError(f"{case.name}: domain_ly_m does not match carrier sin(theta)")
    sigma_kx = case.bandwidth_fraction * kx_carrier
    delta_kx = 2.0 * math.pi / (3.0 * case.domain_lx_m)
    kx_min = max(1.0e-6, kx_carrier - 6.0 * sigma_kx)
    kx_max = kx_carrier + 6.0 * sigma_kx
    kx_grid = np.arange(kx_min, kx_max + 0.5 * delta_kx, delta_kx, dtype=np.float64)

    interface_x_m = 0.5 * case.domain_lx_m
    envelope = np.exp(-0.5 * ((kx_grid - kx_carrier) / sigma_kx) ** 2)
    weights = (
        envelope * np.exp(-1j * kx_grid * (case.packet_center_x_m - interface_x_m)) * delta_kx
    )
    speed_inc = _incident_speed(case)
    omega_grid = speed_inc * np.sqrt(kx_grid**2 + ky_tangential**2)
    return kx_grid, omega_grid, weights, np.array([ky_tangential, kx_carrier])


def _evaluate_wave_fields(
    case: ObliqueCaseConfig,
    x_coords_m: npt.NDArray[np.float64],
    y_coords_m: npt.NDArray[np.float64],
    time_s: float,
) -> dict[str, npt.NDArray[np.complex128]]:
    """Evaluate exact complex wave fields at given unique (x, y) coordinates and time."""
    kx_grid, omega_grid, weights, meta = _build_spectral_modes(case)
    ky_tangential = float(meta[0])
    kx_carrier = float(meta[1])
    interface_x_m = 0.5 * case.domain_lx_m
    x_rel = x_coords_m - interface_x_m
    y_phase = np.exp(1j * ky_tangential * y_coords_m)

    # Evaluate carrier Zoeppritz coefficients for template normalization.
    omega_carrier = _incident_speed(case) * math.hypot(kx_carrier, ky_tangential)
    carrier_coeffs = solve_zoeppritz(
        case.medium1, case.medium2, omega_carrier, ky_tangential, case.incident_mode
    )

    num_points = x_coords_m.size
    left_mask = x_rel <= 1.0e-9
    right_mask = x_rel >= -1.0e-9

    x_left = x_rel[left_mask]
    x_right = x_rel[right_mask]

    incident_displacement = np.zeros((num_points, 3), dtype=np.complex128)
    incident_velocity = np.zeros((num_points, 3), dtype=np.complex128)
    incident_acceleration = np.zeros((num_points, 3), dtype=np.complex128)

    mode_names = ("r_sh", "t_sh") if case.incident_mode == "SH" else ("r_p", "r_s", "t_p", "t_s")
    scattered = {name: np.zeros((num_points, 3), dtype=np.complex128) for name in mode_names}
    templates = {name: np.zeros((num_points, 3), dtype=np.complex128) for name in mode_names}

    for kx_val, omega_val, weight in zip(kx_grid, omega_grid, weights):
        coeffs = solve_zoeppritz(
            case.medium1, case.medium2, float(omega_val), ky_tangential, case.incident_mode
        )
        time_factor = np.exp(-1j * omega_val * time_s)
        amp = weight * time_factor

        k_p1 = omega_val / case.medium1.vp_m_s
        k_s1 = omega_val / case.medium1.vs_m_s
        k_p2 = omega_val / case.medium2.vp_m_s
        k_s2 = omega_val / case.medium2.vs_m_s
        k_inc = k_p1 if case.incident_mode == "P" else k_s1

        pol_inc = _mode_polarization(case.incident_mode, +1, kx_val, ky_tangential, k_inc)
        phase_inc = np.exp(1j * kx_val * x_left)
        contrib_inc = (amp * phase_inc)[:, None] * pol_inc[None, :]
        incident_displacement[left_mask] += contrib_inc
        incident_velocity[left_mask] += (-1j * omega_val) * contrib_inc
        incident_acceleration[left_mask] += (-(omega_val**2)) * contrib_inc

        if case.incident_mode == "SH":
            pol_sh = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
            phase_rs = np.exp(-1j * coeffs.kx_r_s * x_left)
            phase_ts = np.exp(+1j * coeffs.kx_t_s * x_right)
            if abs(carrier_coeffs.r_sh) > 1.0e-12:
                templates["r_sh"][left_mask] += (
                    (amp * (coeffs.r_sh / carrier_coeffs.r_sh)) * phase_rs
                )[:, None] * pol_sh[None, :]
            if abs(carrier_coeffs.t_sh) > 1.0e-12:
                templates["t_sh"][right_mask] += (
                    (amp * (coeffs.t_sh / carrier_coeffs.t_sh)) * phase_ts
                )[:, None] * pol_sh[None, :]
            scattered["r_sh"][left_mask] += (amp * coeffs.r_sh * phase_rs)[:, None] * pol_sh[
                None, :
            ]
            scattered["t_sh"][right_mask] += (amp * coeffs.t_sh * phase_ts)[:, None] * pol_sh[
                None, :
            ]
        else:
            mode_specs = (
                (
                    "r_p",
                    left_mask,
                    x_left,
                    -1,
                    "P",
                    coeffs.kx_r_p,
                    k_p1,
                    coeffs.r_p,
                    carrier_coeffs.r_p,
                ),
                (
                    "r_s",
                    left_mask,
                    x_left,
                    -1,
                    "SV",
                    coeffs.kx_r_s,
                    k_s1,
                    coeffs.r_s,
                    carrier_coeffs.r_s,
                ),
                (
                    "t_p",
                    right_mask,
                    x_right,
                    +1,
                    "P",
                    coeffs.kx_t_p,
                    k_p2,
                    coeffs.t_p,
                    carrier_coeffs.t_p,
                ),
                (
                    "t_s",
                    right_mask,
                    x_right,
                    +1,
                    "SV",
                    coeffs.kx_t_s,
                    k_s2,
                    coeffs.t_s,
                    carrier_coeffs.t_s,
                ),
            )
            for (
                name,
                mask,
                x_side,
                sign,
                wave_type,
                kx_mode,
                k_mode,
                coeff,
                carrier_coeff,
            ) in mode_specs:
                pol = _mode_polarization(wave_type, sign, kx_mode, ky_tangential, k_mode)
                phase = np.exp(1j * sign * kx_mode * x_side)
                scattered[name][mask] += (amp * coeff * phase)[:, None] * pol[None, :]
                if abs(carrier_coeff) > 1.0e-12:
                    templates[name][mask] += ((amp * (coeff / carrier_coeff)) * phase)[
                        :, None
                    ] * pol[None, :]

    result: dict[str, npt.NDArray[np.complex128]] = {
        "incident_displacement": incident_displacement * y_phase[:, None],
        "incident_velocity": incident_velocity * y_phase[:, None],
        "incident_acceleration": incident_acceleration * y_phase[:, None],
    }
    for name in mode_names:
        result[name] = scattered[name] * y_phase[:, None]
        result[f"tpl_{name}"] = templates[name] * y_phase[:, None]
    return result


def _build_mesh_and_write_inputs(
    work_dir: Path, case: ObliqueCaseConfig, nx_elements: int, ny_elements: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, int]:
    """Build 3D y/z-periodic interface mesh, write config/partition/restart HDF5 files."""
    if nx_elements % 2 != 0:
        raise ValueError("nx_elements must be even so the interface aligns on an element face")
    polynomial_order = 4
    ngll = polynomial_order + 1
    nz_elements = 2

    dx_elem = case.domain_lx_m / nx_elements
    dy_elem = case.domain_ly_m / ny_elements
    dz_elem = dx_elem
    domain_lz_m = nz_elements * dz_elem

    gll_points = gll_quadrature_points(polynomial_order)
    quadrature_weights = gll_weights(gll_points, polynomial_order)
    min_gll_spacing = min(dx_elem, dy_elem, dz_elem) * 0.5 * float(np.min(np.diff(gll_points)))
    max_vp = max(case.medium1.vp_m_s, case.medium2.vp_m_s)
    cfl_number = case.solver_dt_s * max_vp / min_gll_spacing
    if cfl_number >= 0.55:
        raise ValueError(
            f"{case.name} ({nx_elements}x{ny_elements}): CFL={cfl_number:.3f} >= 0.55"
        )

    half_x = 0.5 * dx_elem
    half_y = 0.5 * dy_elem
    half_z = 0.5 * dz_elem
    jacobian = half_x * half_y * half_z
    dxi_dx_cell = np.diag([1.0 / half_x, 1.0 / half_y, 1.0 / half_z])
    weight_3d = np.einsum("i,j,k->ijk", quadrature_weights, quadrature_weights, quadrature_weights)

    nx_nodes = nx_elements * polynomial_order + 1
    ny_nodes = ny_elements * polynomial_order
    nz_nodes = nz_elements * polynomial_order
    n_unique_nodes = nx_nodes * ny_nodes * nz_nodes
    n_cells = nx_elements * ny_elements * nz_elements

    ix_grid, iy_grid, iz_grid = np.meshgrid(
        np.arange(nx_elements), np.arange(ny_elements), np.arange(nz_elements), indexing="ij"
    )
    cell_ix = ix_grid.ravel()
    cell_iy = iy_grid.ravel()
    cell_iz = iz_grid.ravel()

    gll_i, gll_j, gll_k = np.meshgrid(
        np.arange(ngll), np.arange(ngll), np.arange(ngll), indexing="ij"
    )
    local_i = gll_i.ravel()
    local_j = gll_j.ravel()
    local_k = gll_k.ravel()

    coords = np.empty((n_cells, ngll, ngll, ngll, 3), dtype=np.float64)
    coords[..., 0] = (
        (2.0 * cell_ix[:, None] + (gll_points[local_i][None, :] + 1.0)) * half_x
    ).reshape(n_cells, ngll, ngll, ngll)
    coords[..., 1] = (
        (2.0 * cell_iy[:, None] + (gll_points[local_j][None, :] + 1.0)) * half_y
    ).reshape(n_cells, ngll, ngll, ngll)
    coords[..., 2] = (
        (2.0 * cell_iz[:, None] + (gll_points[local_k][None, :] + 1.0)) * half_z
    ).reshape(n_cells, ngll, ngll, ngll)

    global_i = cell_ix[:, None] * polynomial_order + local_i[None, :]
    global_j = (cell_iy[:, None] * polynomial_order + local_j[None, :]) % ny_nodes
    global_k = (cell_iz[:, None] * polynomial_order + local_k[None, :]) % nz_nodes
    node_ids = ((global_i * ny_nodes + global_j) * nz_nodes + global_k).astype(np.int32)

    unique_x = np.empty(n_unique_nodes, dtype=np.float64)
    unique_y = np.empty(n_unique_nodes, dtype=np.float64)
    unique_z = np.empty(n_unique_nodes, dtype=np.float64)
    flat_ids = node_ids.ravel()
    flat_coords = coords.reshape(-1, 3)
    unique_x[flat_ids] = flat_coords[:, 0]
    unique_y[flat_ids] = flat_coords[:, 1]
    unique_z[flat_ids] = flat_coords[:, 2]

    is_right = cell_ix >= (nx_elements // 2)
    vp_cell = np.where(is_right, case.medium2.vp_m_s, case.medium1.vp_m_s)
    vs_cell = np.where(is_right, case.medium2.vs_m_s, case.medium1.vs_m_s)
    rho_cell = np.where(is_right, case.medium2.density_kg_m3, case.medium1.density_kg_m3)
    mu_cell = np.where(is_right, case.medium2.mu_pa, case.medium1.mu_pa)
    lambda_cell = np.where(is_right, case.medium2.lambda_pa, case.medium1.lambda_pa)

    mass_cell = rho_cell[:, None, None, None] * jacobian * weight_3d[None, :, :, :]
    global_mass = np.zeros(n_unique_nodes, dtype=np.float64)
    np.add.at(global_mass, flat_ids, mass_cell.ravel())

    final_step = 1 + round(case.final_time_s / case.solver_dt_s)
    nsteps = final_step + 1

    (work_dir / "partitions").mkdir(parents=True, exist_ok=True)
    (work_dir / "output").mkdir(parents=True, exist_ok=True)
    (work_dir / "log").mkdir(parents=True, exist_ok=True)

    with h5py.File(work_dir / "config.h5", "w") as config_file:
        simulation = config_file.create_group("simulation")
        simulation.attrs.update(
            title=case.name,
            polynomial_order=polynomial_order,
            solver_dt=case.solver_dt_s,
            output_dt_s=case.solver_dt_s * final_step,
            snapshot_stride=final_step,
            nsteps=nsteps,
            cfl_safety=0.5,
            snapshot_precision="float64",
            restart_dt_s=0.0,
            log_stride=final_step,
            nx_elements=nx_elements,
            ny_elements=ny_elements,
            nz_elements=nz_elements,
        )
        output_grp = config_file.create_group("output")
        wf_grp = output_grp.create_group("wavefield")
        wf_grp.attrs.update(
            enabled=1,
            dt_s=case.solver_dt_s * final_step,
            stride=final_step,
            precision="float64",
            include_pml=1,
            fields="displacement",
        )
        domain = config_file.create_group("domain")
        domain.attrs.update(
            xmin=0.0,
            xmax=case.domain_lx_m,
            ymin=0.0,
            ymax=case.domain_ly_m,
            zmin=0.0,
            zmax=domain_lz_m,
        )
        source = config_file.create_group("source")
        source.attrs.update(x=0.0, y=0.0, z=0.0)
        source.create_dataset("stf_t", data=np.array([0.0], dtype=np.float64), compression=None)
        source.create_dataset(
            "stf_values", data=np.array([0.0], dtype=np.float64), compression=None
        )
        cells_group = source.create_group("cells")
        cells_group.create_dataset(
            "cell_ids", data=np.array([0], dtype=np.int64), compression=None
        )
        cells_group.create_dataset(
            "weights", data=np.zeros((1, ngll**3), dtype=np.float64), compression=None
        )

    shape = (n_cells, ngll, ngll, ngll)
    with h5py.File(work_dir / "partitions" / "partition_0.h5", "w") as part_file:
        part_group = part_file.create_group("partition")
        part_group.create_dataset(
            "local_cell_ids", data=np.arange(n_cells, dtype=np.int64), compression=None
        )
        part_file.create_group("partition/exchange")
        field = part_file.create_group("field/cell")
        field.attrs["n_rank_node"] = n_unique_nodes
        field.create_dataset("mass", data=mass_cell, compression=None)
        field.create_dataset(
            "jacobian", data=np.full(shape, jacobian, dtype=np.float64), compression=None
        )
        field.create_dataset(
            "density", data=np.broadcast_to(rho_cell[:, None, None, None], shape), compression=None
        )
        field.create_dataset(
            "vp", data=np.broadcast_to(vp_cell[:, None, None, None], shape), compression=None
        )
        field.create_dataset(
            "vs", data=np.broadcast_to(vs_cell[:, None, None, None], shape), compression=None
        )
        field.create_dataset(
            "mu", data=np.broadcast_to(mu_cell[:, None, None, None], shape), compression=None
        )
        field.create_dataset(
            "lambda",
            data=np.broadcast_to(lambda_cell[:, None, None, None], shape),
            compression=None,
        )
        field.create_dataset("damping", data=np.zeros(shape, dtype=np.float64), compression=None)
        field.create_dataset(
            "dxi_dx",
            data=np.broadcast_to(dxi_dx_cell[None, None, None, None, :, :], shape + (3, 3)),
            compression=None,
        )
        field.create_dataset("coords", data=coords, compression=None)
        field.create_dataset("local_cell2global_node", data=node_ids, compression=None)
        field.create_dataset("local_cell2rank_node", data=node_ids, compression=None)

    # Evaluate exact initial condition (uniform in z, so compute on unique (x, y) only).
    xy_keys = np.round(np.column_stack([unique_x, unique_y]), 6)
    unique_xy, inverse_xy = np.unique(xy_keys, axis=0, return_inverse=True)
    initial_xy = _evaluate_wave_fields(case, unique_xy[:, 0], unique_xy[:, 1], time_s=0.0)
    initial_displacement = np.real(initial_xy["incident_displacement"][inverse_xy])
    initial_velocity = np.real(initial_xy["incident_velocity"][inverse_xy])
    initial_acceleration = np.real(initial_xy["incident_acceleration"][inverse_xy])

    peak_init = float(np.max(np.abs(initial_displacement)))
    interface_x_m = 0.5 * case.domain_lx_m
    near_interface = np.abs(unique_x - interface_x_m) < 1.0e-6
    near_left_edge = unique_x < 1.0e-6
    if float(np.max(np.abs(initial_displacement[near_interface]))) / peak_init > 1.0e-7:
        raise ValueError(f"{case.name}: initial packet leaks into interface")
    if float(np.max(np.abs(initial_displacement[near_left_edge]))) / peak_init > 1.0e-7:
        raise ValueError(f"{case.name}: initial packet leaks onto x=0 boundary")

    with h5py.File(work_dir / "output" / "restart_0.h5", "w") as restart_file:
        restart_file.attrs["rank"] = 0
        restart_file.attrs["ngll"] = ngll
        restart_file.attrs["use_global_dof"] = 1
        restart_file.attrs["n_rank_node"] = n_unique_nodes
        restart_file.attrs["step"] = 1
        restart_file.attrs["time_s"] = 0.0
        restart_file.create_dataset(
            "displacement", data=initial_displacement.ravel(), compression=None
        )
        restart_file.create_dataset("velocity", data=initial_velocity.ravel(), compression=None)
        restart_file.create_dataset(
            "acceleration", data=initial_acceleration.ravel(), compression=None
        )
        restart_file.create_dataset(
            "pml_damping", data=np.zeros(n_unique_nodes, dtype=np.float64), compression=None
        )

    return unique_x, unique_y, global_mass, final_step, n_unique_nodes


def _mass_weighted_norm(field: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]) -> float:
    return float(math.sqrt(np.sum(weights[:, None] * field**2)))


def _mass_weighted_inner(
    field_a: npt.NDArray[np.float64],
    field_b: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
) -> float:
    return float(np.sum(weights[:, None] * field_a * field_b))


def run_case_mesh(
    case: ObliqueCaseConfig,
    nx_elements: int,
    ny_elements: int,
    solver_path: Path | None = None,
    work_root: Path | None = None,
) -> list[dict[str, object]]:
    """Run one 3D SEM oblique interface test and return Zoeppritz metric rows."""
    resolved_solver = resolve_solver() if solver_path is None else Path(solver_path)
    use_default_root = work_root is None
    tmp_root = PROJECT_ROOT / "tmp" / "zoeppritz" if use_default_root else Path(work_root)
    created_root = use_default_root and not tmp_root.exists()
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"{case.name}_") as work_str:
            work_dir = Path(work_str)
            unique_x, unique_y, global_mass, final_step, n_unique_nodes = (
                _build_mesh_and_write_inputs(work_dir, case, nx_elements, ny_elements)
            )
            subprocess.run(
                [str(resolved_solver), "--output-dir", "output", "--resume"],
                cwd=work_dir,
                check=True,
                capture_output=True,
                text=True,
            )

            # Read deduplicated rank-level nodal displacement directly via wavefield_map_0.h5.
            with h5py.File(work_dir / "output" / "wavefield_map_0.h5", "r") as map_file:
                output_node_rank = np.asarray(map_file["output_node_rank"], dtype=np.int32)
            record_path = work_dir / "output" / f"record_0_{final_step}.h5"
            with h5py.File(record_path, "r") as record_file:
                nodal_disp = np.asarray(record_file["displacement"][0], dtype=np.float64)

            sem_displacement = np.zeros((n_unique_nodes, 3), dtype=np.float64)
            sem_displacement[output_node_rank] = nodal_disp
    finally:
        if created_root:
            try:
                tmp_root.rmdir()
            except OSError:
                pass

    if not np.all(np.isfinite(sem_displacement)):
        raise RuntimeError(f"Non-finite displacement in zoeppritz case {case.name}")

    elapsed_time_s = (final_step - 1) * case.solver_dt_s
    xy_keys = np.round(np.column_stack([unique_x, unique_y]), 6)
    unique_xy, inverse_xy = np.unique(xy_keys, axis=0, return_inverse=True)
    exact_xy = _evaluate_wave_fields(case, unique_xy[:, 0], unique_xy[:, 1], time_s=elapsed_time_s)

    interface_x_m = 0.5 * case.domain_lx_m
    left_mask = unique_x < interface_x_m - 1.0e-6
    right_mask = unique_x > interface_x_m + 1.0e-6

    ky_tangential = 2.0 * math.pi / case.domain_ly_m
    kx_carrier = 2.0 * math.pi / case.wavelength_m * math.cos(math.radians(case.angle_deg))
    omega_carrier = _incident_speed(case) * math.hypot(kx_carrier, ky_tangential)
    carrier_coeffs = solve_zoeppritz(
        case.medium1, case.medium2, omega_carrier, ky_tangential, case.incident_mode
    )

    exact_inc = np.real(exact_xy["incident_displacement"][inverse_xy])
    if case.incident_mode == "SH":
        exact_left = exact_inc + np.real(exact_xy["r_sh"][inverse_xy])
        exact_right = np.real(exact_xy["t_sh"][inverse_xy])
    else:
        exact_left = exact_inc + np.real(exact_xy["r_p"][inverse_xy] + exact_xy["r_s"][inverse_xy])
        exact_right = np.real(exact_xy["t_p"][inverse_xy] + exact_xy["t_s"][inverse_xy])

    edge_mask = (unique_x < 1.0e-6) | (unique_x > case.domain_lx_m - 1.0e-6)
    peak_final = float(np.max(np.abs(sem_displacement)))
    edge_leakage = float(np.max(np.abs(sem_displacement[edge_mask]))) / peak_final

    left_ref_norm = _mass_weighted_norm(exact_left[left_mask], global_mass[left_mask])
    right_ref_norm = _mass_weighted_norm(exact_right[right_mask], global_mass[right_mask])
    ref_scale = max(left_ref_norm, right_ref_norm)
    rows: list[dict[str, object]] = []
    if left_ref_norm > 1.0e-3 * ref_scale:
        left_l2 = (
            _mass_weighted_norm(
                sem_displacement[left_mask] - exact_left[left_mask], global_mass[left_mask]
            )
            / left_ref_norm
        )
        rows.append(
            {
                "case": case.name,
                "mesh": f"{nx_elements}x{ny_elements}x2",
                "side": -1,
                "mode": "full_field",
                "expected_real": 1.0,
                "expected_imag": 0.0,
                "measured_real": 1.0,
                "measured_imag": 0.0,
                "coeff_abs_error": 0.0,
                "waveform_rel_l2_percent": 100.0 * left_l2,
                "edge_leakage": edge_leakage,
            }
        )
    if right_ref_norm > 1.0e-3 * ref_scale:
        right_l2 = (
            _mass_weighted_norm(
                sem_displacement[right_mask] - exact_right[right_mask], global_mass[right_mask]
            )
            / right_ref_norm
        )
        rows.append(
            {
                "case": case.name,
                "mesh": f"{nx_elements}x{ny_elements}x2",
                "side": 1,
                "mode": "full_field",
                "expected_real": 1.0,
                "expected_imag": 0.0,
                "measured_real": 1.0,
                "measured_imag": 0.0,
                "coeff_abs_error": 0.0,
                "waveform_rel_l2_percent": 100.0 * right_l2,
                "edge_leakage": edge_leakage,
            }
        )

    if case.incident_mode == "SH":
        in_plane_leak = _mass_weighted_norm(
            sem_displacement[:, :2], global_mass
        ) / _mass_weighted_norm(sem_displacement[:, 2:3], global_mass)
        for side, mask, mode_name, expected in (
            (-1, left_mask, "r_sh", carrier_coeffs.r_sh),
            (1, right_mask, "t_sh", carrier_coeffs.t_sh),
        ):
            template_field = np.real(exact_xy[f"tpl_{mode_name}"][inverse_xy])[mask]
            exact_mode = np.real(exact_xy[mode_name][inverse_xy])[mask]
            mass_weights_side = global_mass[mask]
            measured_val = _mass_weighted_inner(
                sem_displacement[mask], template_field, mass_weights_side
            ) / _mass_weighted_inner(template_field, template_field, mass_weights_side)
            mode_l2 = _mass_weighted_norm(
                sem_displacement[mask] - exact_mode, mass_weights_side
            ) / _mass_weighted_norm(exact_mode, mass_weights_side)
            rows.append(
                {
                    "case": case.name,
                    "mesh": f"{nx_elements}x{ny_elements}x2",
                    "side": side,
                    "mode": mode_name,
                    "expected_real": float(expected.real),
                    "expected_imag": float(expected.imag),
                    "measured_real": float(measured_val),
                    "measured_imag": 0.0,
                    "coeff_abs_error": float(abs(measured_val - expected)),
                    "waveform_rel_l2_percent": 100.0 * mode_l2,
                    "edge_leakage": float(in_plane_leak),
                }
            )
        return rows

    side_specs = (
        (-1, left_mask, ("r_p", "r_s"), (carrier_coeffs.r_p, carrier_coeffs.r_s)),
        (1, right_mask, ("t_p", "t_s"), (carrier_coeffs.t_p, carrier_coeffs.t_s)),
    )
    is_complex_case = case.name.startswith("postcritical")
    for side, mask, mode_pair, expected_pair in side_specs:
        mass_weights_side = global_mass[mask]
        observed_side = (
            sem_displacement[mask] - exact_inc[mask] if side < 0 else sem_displacement[mask]
        )
        active_modes = [
            (mode_name, expected_coeff)
            for mode_name, expected_coeff in zip(mode_pair, expected_pair)
            if abs(expected_coeff) > 1.0e-12
        ]
        exact_modes = {
            mode_name: np.real(exact_xy[mode_name][inverse_xy])[mask]
            for mode_name, _ in active_modes
        }
        basis_vecs: list[npt.NDArray[np.float64]] = []
        basis_meta: list[tuple[str, str]] = []
        for mode_name, _ in active_modes:
            template_complex = exact_xy[f"tpl_{mode_name}"][inverse_xy][mask]
            basis_vecs.append(np.real(template_complex))
            basis_meta.append((mode_name, "real"))
            if is_complex_case:
                basis_vecs.append(-np.imag(template_complex))
                basis_meta.append((mode_name, "imag"))

        n_basis = len(basis_vecs)
        gram = np.empty((n_basis, n_basis), dtype=np.float64)
        rhs = np.empty(n_basis, dtype=np.float64)
        for i in range(n_basis):
            rhs[i] = _mass_weighted_inner(basis_vecs[i], observed_side, mass_weights_side)
            for j in range(n_basis):
                gram[i, j] = _mass_weighted_inner(basis_vecs[i], basis_vecs[j], mass_weights_side)
        solved = np.linalg.solve(gram, rhs)
        measured_map: dict[str, complex] = {mode_name: 0.0j for mode_name, _ in active_modes}
        for value, (mode_name, part_name) in zip(solved, basis_meta):
            if part_name == "real":
                measured_map[mode_name] += float(value)
            else:
                measured_map[mode_name] += 1j * float(value)

        for mode_name, expected_coeff in active_modes:
            other_exact = sum(
                (vec for other_name, vec in exact_modes.items() if other_name != mode_name),
                np.zeros_like(observed_side),
            )
            isolated_err = _mass_weighted_norm(
                (observed_side - other_exact) - exact_modes[mode_name], mass_weights_side
            ) / _mass_weighted_norm(exact_modes[mode_name], mass_weights_side)
            measured_coeff = measured_map[mode_name]
            rows.append(
                {
                    "case": case.name,
                    "mesh": f"{nx_elements}x{ny_elements}x2",
                    "side": side,
                    "mode": mode_name,
                    "expected_real": float(expected_coeff.real),
                    "expected_imag": float(expected_coeff.imag),
                    "measured_real": float(measured_coeff.real),
                    "measured_imag": float(measured_coeff.imag),
                    "coeff_abs_error": float(abs(measured_coeff - expected_coeff)),
                    "waveform_rel_l2_percent": 100.0 * isolated_err,
                    "edge_leakage": edge_leakage,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases",
        nargs="*",
        help="Optional subset of case names (default: uniform_p_30deg sanity + all 4 interface cases)",
    )
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "zoeppritz.csv")
    args = parser.parse_args()

    all_cases = {case.name: case for case in (UNIFORM_SANITY_CASE, *INTERFACE_CASES)}
    selected_names = args.cases or list(all_cases.keys())

    fieldnames = [
        "case",
        "mesh",
        "side",
        "mode",
        "expected_real",
        "expected_imag",
        "measured_real",
        "measured_imag",
        "coeff_abs_error",
        "waveform_rel_l2_percent",
        "edge_leakage",
    ]
    all_rows: list[dict[str, object]] = []
    for name in selected_names:
        case = all_cases[name]
        for nx_elem, ny_elem in case.meshes:
            rows = run_case_mesh(case, nx_elem, ny_elem)
            all_rows.extend(rows)
            for row in rows:
                print(
                    f"{row['case']:22s} {row['mesh']:10s} side={row['side']:2d} "
                    f"mode={row['mode']:10s} "
                    f"exp=({row['expected_real']:+.6f}{row['expected_imag']:+.6f}j) "
                    f"meas=({row['measured_real']:+.6f}{row['measured_imag']:+.6f}j) "
                    f"err={row['coeff_abs_error']:.3e} "
                    f"l2={row['waveform_rel_l2_percent']:.4f}% "
                    f"leak={row['edge_leakage']:.2e}",
                    flush=True,
                )

    if not all_rows:
        raise RuntimeError("No Zoeppritz result rows produced")
    for row in all_rows:
        if not (
            np.isfinite(float(row["coeff_abs_error"]))
            and np.isfinite(float(row["waveform_rel_l2_percent"]))
            and np.isfinite(float(row["edge_leakage"]))
        ):
            raise RuntimeError(f"Non-finite metric in Zoeppritz row: {row}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
