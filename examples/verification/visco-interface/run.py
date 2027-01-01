#!/usr/bin/env python3
"""Viscoelastic planar interface complex-wavenumber Zoeppritz verification.

Tests oblique P-SV and SH wave packets crossing a welded planar interface with
simultaneous contrasts in elastic moduli and finite (Q_mu, Q_kappa) using exact
3-mechanism SLS initial memory states passed directly to the solver. Verifies:
  1. Full-domain viscoelastic displacement, velocity, strain, stress, pressure.
  2. Complex Zoeppritz reflection/transmission/conversion coefficients.
  3. Interface station normal-traction continuity and strain/tangential-stress jumps.
  4. Active SLS memory subtraction (anelastic stress differs from elastic trial stress).
"""

from __future__ import annotations

import argparse
import math
import os
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.sem_output import load_station_output  # noqa: E402
from preprocess.attenuation import (  # noqa: E402
    compute_tau_from_q,
    compute_unrelaxed_modulus_scale,
)
from preprocess.gll_geometry import gll_quadrature_points, gll_weights  # noqa: E402
from preprocess.station_locator import locate_stations  # noqa: E402

ALL_FIELDS = (
    "displacement",
    "velocity",
    "acceleration",
    "strain",
    "stress",
    "rotation",
    "divergence",
    "pressure",
)


@dataclass(frozen=True)
class ViscoelasticMedium:
    """Isotropic 3-mechanism SLS viscoelastic medium defined at reference_hz."""

    vp_ref_m_s: float
    vs_ref_m_s: float
    density_kg_m3: float
    q_mu: float
    q_kappa: float
    reference_hz: float = 1.0
    n_sls: int = 3

    def sls_parameters(
        self,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
        float,
        float,
    ]:
        dummy_mu = np.full((1, 1, 1, 1), self.q_mu, dtype=np.float64)
        dummy_kappa = np.full((1, 1, 1, 1), self.q_kappa, dtype=np.float64)
        tau_sigma, tau_epsilon_mu = compute_tau_from_q(
            dummy_mu, 1, n_sls=self.n_sls, f0=self.reference_hz
        )
        _, tau_epsilon_kappa = compute_tau_from_q(
            dummy_kappa, 1, n_sls=self.n_sls, f0=self.reference_hz
        )
        tau_sigma_1d = tau_sigma.ravel()
        tau_eps_mu_1d = tau_epsilon_mu.ravel()
        tau_eps_kappa_1d = tau_epsilon_kappa.ravel()

        shear_ref = self.density_kg_m3 * self.vs_ref_m_s**2
        bulk_ref = self.density_kg_m3 * (self.vp_ref_m_s**2 - 4.0 * self.vs_ref_m_s**2 / 3.0)
        shear_scale = float(
            compute_unrelaxed_modulus_scale(tau_sigma, tau_epsilon_mu, self.reference_hz).item()
        )
        bulk_scale = float(
            compute_unrelaxed_modulus_scale(tau_sigma, tau_epsilon_kappa, self.reference_hz).item()
        )
        mu_unrelaxed = shear_ref * shear_scale
        kappa_unrelaxed = bulk_ref * bulk_scale
        lambda_unrelaxed = kappa_unrelaxed - 2.0 * mu_unrelaxed / 3.0

        ratio_mu = tau_eps_mu_1d / tau_sigma_1d
        weights_mu = (ratio_mu - 1.0) / np.sum(ratio_mu)
        ratio_kappa = tau_eps_kappa_1d / tau_sigma_1d
        weights_kappa = (ratio_kappa - 1.0) / np.sum(ratio_kappa)
        return (
            tau_sigma_1d,
            tau_eps_mu_1d,
            tau_eps_kappa_1d,
            weights_mu,
            weights_kappa,
            mu_unrelaxed,
            lambda_unrelaxed,
            kappa_unrelaxed,
        )

    def complex_moduli(self, omega_rad_s: float) -> tuple[complex, complex, complex]:
        """Return (mu*, lambda*, kappa*) for time dependence exp(-i omega t)."""
        (
            tau_sigma,
            _tau_eps_mu,
            _tau_eps_kappa,
            weights_mu,
            weights_kappa,
            mu_u,
            _lambda_u,
            kappa_u,
        ) = self.sls_parameters()
        # In exp(-i omega t), dR_l/dt + R_l/tau_sigma = (M_u w_l / tau_sigma) * strain
        # => R_l = M_u w_l / (1 - i omega tau_sigma) * strain.
        denom = 1.0 - 1j * omega_rad_s * tau_sigma
        mu_star = complex(mu_u * (1.0 - np.sum(weights_mu / denom)))
        kappa_star = complex(kappa_u * (1.0 - np.sum(weights_kappa / denom)))
        lambda_star = kappa_star - 2.0 * mu_star / 3.0
        return mu_star, lambda_star, kappa_star


MEDIUM1 = ViscoelasticMedium(
    vp_ref_m_s=4000.0,
    vs_ref_m_s=2400.0,
    density_kg_m3=2500.0,
    q_mu=25.0,
    q_kappa=40.0,
    reference_hz=2.0,
)
MEDIUM2 = ViscoelasticMedium(
    vp_ref_m_s=5200.0,
    vs_ref_m_s=3100.0,
    density_kg_m3=2800.0,
    q_mu=60.0,
    q_kappa=100.0,
    reference_hz=2.0,
)


def _principal_wavenumber(k_normal_squared: complex) -> complex:
    root = complex(np.sqrt(k_normal_squared))
    if root.imag < 0.0 or (abs(root.imag) < 1.0e-15 and root.real < 0.0):
        root = -root
    return root


def _mode_polarization(
    mode: str,
    direction_sign: int,
    kx_normal: complex,
    ky_tangential: float,
    wavenumber_total: complex,
) -> npt.NDArray[np.complex128]:
    signed_kx = direction_sign * kx_normal
    if mode == "P":
        return np.array([signed_kx / wavenumber_total, ky_tangential / wavenumber_total, 0.0])
    if mode == "SV":
        return np.array([-ky_tangential / wavenumber_total, signed_kx / wavenumber_total, 0.0])
    if mode == "SH":
        return np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    raise ValueError(f"Unsupported mode: {mode}")


def _traction_x_over_i(
    mu_star: complex,
    lambda_star: complex,
    signed_kx: complex,
    ky_tangential: float,
    polarization: npt.NDArray[np.complex128],
) -> tuple[complex, complex, complex]:
    sxx = (lambda_star + 2.0 * mu_star) * signed_kx * polarization[0] + (
        lambda_star * ky_tangential * polarization[1]
    )
    sxy = mu_star * (ky_tangential * polarization[0] + signed_kx * polarization[1])
    sxz = mu_star * signed_kx * polarization[2]
    return complex(sxx), complex(sxy), complex(sxz)


def solve_visco_zoeppritz(
    medium1: ViscoelasticMedium,
    medium2: ViscoelasticMedium,
    omega_rad_s: float,
    ky_tangential: float,
    incident_mode: str,
) -> dict[str, complex]:
    """Solve exact complex-wavenumber viscoelastic Zoeppritz continuity at x = x_int."""
    mu1, lam1, _ = medium1.complex_moduli(omega_rad_s)
    mu2, lam2, _ = medium2.complex_moduli(omega_rad_s)
    kp1 = omega_rad_s * np.sqrt(medium1.density_kg_m3 / (lam1 + 2.0 * mu1))
    ks1 = omega_rad_s * np.sqrt(medium1.density_kg_m3 / mu1)
    kp2 = omega_rad_s * np.sqrt(medium2.density_kg_m3 / (lam2 + 2.0 * mu2))
    ks2 = omega_rad_s * np.sqrt(medium2.density_kg_m3 / mu2)

    kx_rp = _principal_wavenumber(kp1**2 - ky_tangential**2)
    kx_rs = _principal_wavenumber(ks1**2 - ky_tangential**2)
    kx_tp = _principal_wavenumber(kp2**2 - ky_tangential**2)
    kx_ts = _principal_wavenumber(ks2**2 - ky_tangential**2)

    if incident_mode == "SH":
        denom = mu1 * kx_rs + mu2 * kx_ts
        r_sh = (mu1 * kx_rs - mu2 * kx_ts) / denom
        t_sh = (2.0 * mu1 * kx_rs) / denom
        return {
            "kx_inc": kx_rs,
            "kx_rp": kx_rp,
            "kx_rs": kx_rs,
            "kx_tp": kx_tp,
            "kx_ts": kx_ts,
            "r_p": 0.0j,
            "r_s": 0.0j,
            "t_p": 0.0j,
            "t_s": 0.0j,
            "r_sh": complex(r_sh),
            "t_sh": complex(t_sh),
        }

    kx_inc = kx_rp if incident_mode == "P" else kx_rs
    k_inc = kp1 if incident_mode == "P" else ks1
    pol_inc = _mode_polarization(incident_mode, +1, kx_inc, ky_tangential, k_inc)
    pol_rp = _mode_polarization("P", -1, kx_rp, ky_tangential, kp1)
    pol_rs = _mode_polarization("SV", -1, kx_rs, ky_tangential, ks1)
    pol_tp = _mode_polarization("P", +1, kx_tp, ky_tangential, kp2)
    pol_ts = _mode_polarization("SV", +1, kx_ts, ky_tangential, ks2)

    t_inc = _traction_x_over_i(mu1, lam1, +kx_inc, ky_tangential, pol_inc)
    t_rp = _traction_x_over_i(mu1, lam1, -kx_rp, ky_tangential, pol_rp)
    t_rs = _traction_x_over_i(mu1, lam1, -kx_rs, ky_tangential, pol_rs)
    t_tp = _traction_x_over_i(mu2, lam2, +kx_tp, ky_tangential, pol_tp)
    t_ts = _traction_x_over_i(mu2, lam2, +kx_ts, ky_tangential, pol_ts)

    matrix = np.array(
        [
            [pol_rp[0], pol_rs[0], -pol_tp[0], -pol_ts[0]],
            [pol_rp[1], pol_rs[1], -pol_tp[1], -pol_ts[1]],
            [t_rp[0], t_rs[0], -t_tp[0], -t_ts[0]],
            [t_rp[1], t_rs[1], -t_tp[1], -t_ts[1]],
        ],
        dtype=np.complex128,
    )
    rhs = np.array([-pol_inc[0], -pol_inc[1], -t_inc[0], -t_inc[1]], dtype=np.complex128)
    r_p, r_s, t_p, t_s = np.linalg.solve(matrix, rhs)
    return {
        "kx_inc": kx_inc,
        "kx_rp": kx_rp,
        "kx_rs": kx_rs,
        "kx_tp": kx_tp,
        "kx_ts": kx_ts,
        "r_p": complex(r_p),
        "r_s": complex(r_s),
        "t_p": complex(t_p),
        "t_s": complex(t_s),
        "r_sh": 0.0j,
        "t_sh": 0.0j,
    }


def _evaluate_packet_on_side(
    *,
    incident_mode: str,
    side: int,
    x_coords: npt.NDArray[np.float64],
    y_coords: npt.NDArray[np.float64],
    time_s: float,
    x_interface_m: float,
    x_center_m: float,
    f0_hz: float,
    angle_deg: float,
    bandwidth_fraction: float,
    medium1: ViscoelasticMedium,
    medium2: ViscoelasticMedium,
    amplitude_m: float = 1.0,
    mode_filter: str | None = None,
) -> dict[str, npt.NDArray[np.float64]]:
    """Synthesize narrowband Gaussian viscoelastic packet fields on one side of the interface."""
    medium = medium1 if side == 1 else medium2
    omega_0 = 2.0 * np.pi * f0_hz
    mu1_0, lam1_0, _ = medium1.complex_moduli(omega_0)
    c1_0 = float(
        np.real(
            np.sqrt((lam1_0 + 2.0 * mu1_0) / medium1.density_kg_m3)
            if incident_mode == "P"
            else np.sqrt(mu1_0 / medium1.density_kg_m3)
        )
    )
    ky_tangential = (omega_0 / c1_0) * math.sin(math.radians(angle_deg))

    # Spectral quadrature over real frequencies where incident wave has fixed ky.
    sigma_f = bandwidth_fraction * f0_hz
    # Resolve the converted P branch close to critical incidence for SV packets.
    n_freq = 481 if incident_mode == "SV" else 121
    # Keep frequencies well above cut-off ky * c1_real so incident wave is propagating.
    f_min = max(f0_hz - 6.0 * sigma_f, 1.08 * f0_hz * math.sin(math.radians(angle_deg)))
    f_max = f0_hz + 6.0 * sigma_f
    freq_grid = np.linspace(f_min, f_max, n_freq)
    df = float(freq_grid[1] - freq_grid[0])
    spectral_weights = np.exp(-0.5 * ((freq_grid - f0_hz) / sigma_f) ** 2) * df
    spectral_weights /= np.sum(spectral_weights)

    tau_sigma, _, _, weights_mu, weights_kappa, mu_u, lam_u, kappa_u = medium.sls_parameters()
    # All frequencies share the same tangential wavenumber.
    normal_positions, position_index = np.unique(x_coords, return_inverse=True)
    n_pts = normal_positions.size

    disp = np.zeros((n_pts, 3), dtype=np.complex128)
    vel = np.zeros((n_pts, 3), dtype=np.complex128)
    acc = np.zeros((n_pts, 3), dtype=np.complex128)
    strain = np.zeros((n_pts, 6), dtype=np.complex128)
    stress = np.zeros((n_pts, 6), dtype=np.complex128)
    rmemory = np.zeros((n_pts, 3, 6), dtype=np.complex128)

    dx_int = normal_positions - x_interface_m
    dx_init = x_center_m - x_interface_m

    for freq_hz, weight in zip(freq_grid, spectral_weights):
        omega = 2.0 * np.pi * freq_hz
        mu_star, lam_star, _ = medium.complex_moduli(omega)
        kp = omega * np.sqrt(medium.density_kg_m3 / (lam_star + 2.0 * mu_star))
        ks = omega * np.sqrt(medium.density_kg_m3 / mu_star)
        z_coeff = solve_visco_zoeppritz(medium1, medium2, omega, ky_tangential, incident_mode)

        modes: list[tuple[str, complex, complex, npt.NDArray[np.complex128]]] = []
        if side == 1:
            k_inc = kp if incident_mode == "P" else ks
            pol_inc = _mode_polarization(
                incident_mode, +1, z_coeff["kx_inc"], ky_tangential, k_inc
            )
            modes.append(("inc", 1.0 + 0.0j, +z_coeff["kx_inc"], pol_inc))
            if incident_mode == "SH":
                pol_r = _mode_polarization("SH", -1, z_coeff["kx_rs"], ky_tangential, ks)
                modes.append(("r_sh", z_coeff["r_sh"], -z_coeff["kx_rs"], pol_r))
            else:
                pol_rp = _mode_polarization("P", -1, z_coeff["kx_rp"], ky_tangential, kp)
                pol_rs = _mode_polarization("SV", -1, z_coeff["kx_rs"], ky_tangential, ks)
                modes.append(("r_p", z_coeff["r_p"], -z_coeff["kx_rp"], pol_rp))
                modes.append(("r_s", z_coeff["r_s"], -z_coeff["kx_rs"], pol_rs))
        else:
            if incident_mode == "SH":
                pol_t = _mode_polarization("SH", +1, z_coeff["kx_ts"], ky_tangential, ks)
                modes.append(("t_sh", z_coeff["t_sh"], +z_coeff["kx_ts"], pol_t))
            else:
                pol_tp = _mode_polarization("P", +1, z_coeff["kx_tp"], ky_tangential, kp)
                pol_ts = _mode_polarization("SV", +1, z_coeff["kx_ts"], ky_tangential, ks)
                modes.append(("t_p", z_coeff["t_p"], +z_coeff["kx_tp"], pol_tp))
                modes.append(("t_s", z_coeff["t_s"], +z_coeff["kx_ts"], pol_ts))

        # Reference incident phase at the interface so packet center is x_center_m at t=0.
        incident_shift = np.exp(-1j * z_coeff["kx_inc"] * dx_init)
        sls_denom = 1.0 - 1j * omega * tau_sigma

        for mode_label, amp_coeff, signed_kx, pol in modes:
            if mode_filter is not None and mode_label != mode_filter:
                continue
            if abs(amp_coeff) == 0.0:
                continue
            phase = np.exp(1j * (signed_kx * dx_int - omega * time_s))
            factor = amplitude_m * weight * amp_coeff * incident_shift * phase
            disp += factor[:, None] * pol[None, :]
            vel += (-1j * omega * factor)[:, None] * pol[None, :]
            acc += (-(omega**2) * factor)[:, None] * pol[None, :]

            # Strain components (xx, yy, zz, xy, xz, yz)
            eps_xx = 1j * signed_kx * pol[0] * factor
            eps_yy = 1j * ky_tangential * pol[1] * factor
            eps_zz = np.zeros_like(eps_xx)
            eps_xy = 0.5j * (ky_tangential * pol[0] + signed_kx * pol[1]) * factor
            eps_xz = 0.5j * signed_kx * pol[2] * factor
            eps_yz = 0.5j * ky_tangential * pol[2] * factor
            strain_mode = np.column_stack([eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz])
            strain += strain_mode

            trace_mode = eps_xx + eps_yy
            stress[:, 0] += lam_star * trace_mode + 2.0 * mu_star * eps_xx
            stress[:, 1] += lam_star * trace_mode + 2.0 * mu_star * eps_yy
            stress[:, 2] += lam_star * trace_mode
            stress[:, 3] += 2.0 * mu_star * eps_xy
            stress[:, 4] += 2.0 * mu_star * eps_xz
            stress[:, 5] += 2.0 * mu_star * eps_yz

            # SLS Voigt order: (dev_xx, dev_yy, trace, xy, xz, yz)
            sls_strain = np.column_stack(
                [
                    eps_xx - trace_mode / 3.0,
                    eps_yy - trace_mode / 3.0,
                    trace_mode,
                    eps_xy,
                    eps_xz,
                    eps_yz,
                ]
            )
            for mech in range(medium.n_sls):
                mu_fac = 2.0 * mu_u * weights_mu[mech] / sls_denom[mech]
                kappa_fac = kappa_u * weights_kappa[mech] / sls_denom[mech]
                rmemory[:, mech, 0] += mu_fac * sls_strain[:, 0]
                rmemory[:, mech, 1] += mu_fac * sls_strain[:, 1]
                rmemory[:, mech, 2] += kappa_fac * sls_strain[:, 2]
                rmemory[:, mech, 3] += mu_fac * sls_strain[:, 3]
                rmemory[:, mech, 4] += mu_fac * sls_strain[:, 4]
                rmemory[:, mech, 5] += mu_fac * sls_strain[:, 5]

    tangential_phase = np.exp(1j * ky_tangential * y_coords)

    def real_field(values):
        phase_shape = (len(y_coords),) + (1,) * (values.ndim - 1)
        return (values[position_index] * tangential_phase.reshape(phase_shape)).real

    disp_r = real_field(disp)
    vel_r = real_field(vel)
    acc_r = real_field(acc)
    strain_r = real_field(strain)
    stress_r = real_field(stress)
    pressure_r = -(stress_r[:, 0] + stress_r[:, 1] + stress_r[:, 2]) / 3.0
    trace_r = strain_r[:, 0] + strain_r[:, 1] + strain_r[:, 2]
    sls_strain_old_r = np.column_stack(
        [
            strain_r[:, 0] - trace_r / 3.0,
            strain_r[:, 1] - trace_r / 3.0,
            trace_r,
            strain_r[:, 3],
            strain_r[:, 4],
            strain_r[:, 5],
        ]
    )
    elastic_trial_stress = np.column_stack(
        [
            lam_u * trace_r + 2.0 * mu_u * strain_r[:, 0],
            lam_u * trace_r + 2.0 * mu_u * strain_r[:, 1],
            lam_u * trace_r + 2.0 * mu_u * strain_r[:, 2],
            2.0 * mu_u * strain_r[:, 3],
            2.0 * mu_u * strain_r[:, 4],
            2.0 * mu_u * strain_r[:, 5],
        ]
    )
    return {
        "displacement": disp_r,
        "velocity": vel_r,
        "acceleration": acc_r,
        "strain": strain_r,
        "stress": stress_r,
        "pressure": pressure_r,
        "rmemory_sls": real_field(rmemory),
        "sls_strain_old": sls_strain_old_r,
        "elastic_trial_stress": elastic_trial_stress,
    }


def _evaluate_packet_on_side_xy(
    *,
    incident_mode: str,
    side: int,
    coords: npt.NDArray[np.float64],
    time_s: float,
    x_interface_m: float,
    x_center_m: float,
    f0_hz: float,
    angle_deg: float,
    bandwidth_fraction: float,
    medium1: ViscoelasticMedium,
    medium2: ViscoelasticMedium,
    amplitude_m: float = 1.0,
    mode_filter: str | None = None,
) -> dict[str, npt.NDArray[np.float64]]:
    """Evaluate z-independent packet fields on deduplicated (x, y) coordinates."""
    xy_keys = np.round(coords[:, :2], 6)
    unique_xy, inverse_xy = np.unique(xy_keys, axis=0, return_inverse=True)
    fields_xy = _evaluate_packet_on_side(
        incident_mode=incident_mode,
        side=side,
        x_coords=unique_xy[:, 0],
        y_coords=unique_xy[:, 1],
        time_s=time_s,
        x_interface_m=x_interface_m,
        x_center_m=x_center_m,
        f0_hz=f0_hz,
        angle_deg=angle_deg,
        bandwidth_fraction=bandwidth_fraction,
        medium1=medium1,
        medium2=medium2,
        amplitude_m=amplitude_m,
        mode_filter=mode_filter,
    )
    return {name: values[inverse_xy] for name, values in fields_xy.items()}


def _relative_l2(candidate: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]) -> float:
    return float(
        np.linalg.norm((candidate - reference).ravel())
        / max(np.linalg.norm(reference.ravel()), 1.0e-300)
    )


def _resolve_solver(backend: str) -> tuple[str, Path]:
    if backend == "auto":
        try:
            subprocess.run(
                ["nvidia-smi"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            backend = "cuda"
        except (FileNotFoundError, subprocess.CalledProcessError):
            backend = "cpu"
    bin_dir = Path(os.environ.get("SEM_BIN_DIR", PROJECT_ROOT / "bin"))
    executable = f"sem_interface_{backend}"
    solver_path = bin_dir / executable
    if not solver_path.is_file():
        raise FileNotFoundError(f"Solver binary not found: {solver_path}")
    return backend, solver_path


def propagate(
    solver_path,
    title,
    order,
    dimensions,
    lengths,
    solver_dt_s,
    final_step,
    station_stride,
    station_loc,
    coords,
    node_ids,
    mass_cell,
    jacobian_val,
    dxi_dx_cell,
    rho_arr,
    vp_arr,
    vs_arr,
    mu_cell,
    lam_cell,
    relaxation_times,
    initial_state,
    *,
    stations_only=False,
    archive=None,
    cpml_fields=None,
    pml_xmax=0,
):
    """Run one single-rank packet, optionally returning full fields in memory."""
    nx_elements, ny_elements, nz_elements = dimensions
    lx_m, ly_m, lz_m = lengths
    shape = coords.shape[:-1]
    n_cells, ngll = shape[:2]
    n_local_total = n_cells * ngll**3
    n_unique_nodes = int(node_ids.max()) + 1
    nsteps = final_step + 1
    tau_sigma_arr, tau_emu_arr, tau_eka_arr = relaxation_times
    tmp_root = PROJECT_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"{title}_") as work_str:
        work_dir = Path(work_str)
        (work_dir / "partitions").mkdir()
        (work_dir / "output").mkdir()
        (work_dir / "log").mkdir()

        with h5py.File(work_dir / "config.h5", "w") as config_file:
            config_file.create_group("simulation").attrs.update(
                title=title,
                polynomial_order=order,
                solver_dt=solver_dt_s,
                output_dt_s=solver_dt_s * final_step,
                snapshot_stride=final_step,
                nsteps=nsteps,
                cfl_safety=0.5,
                snapshot_precision="float64",
                restart_dt_s=0.0,
                log_stride=final_step,
                pml_xmax=pml_xmax,
                pml_xmin=0,
                pml_ymin=0,
                pml_ymax=0,
                pml_zmin=0,
                pml_zmax=0,
                nx_elements=nx_elements,
                ny_elements=ny_elements,
                nz_elements=nz_elements,
            )
            config_file.create_group("output/wavefield").attrs.update(
                enabled=0,
                dt_s=solver_dt_s * final_step,
                stride=final_step,
                precision="float64",
                include_pml=1,
                fields=",".join(ALL_FIELDS),
            )
            st_grp = config_file.create_group("output/stations")
            st_grp.attrs.update(
                enabled=1,
                dt_s=solver_dt_s * station_stride,
                stride=station_stride,
                precision="float64",
                fields=",".join(ALL_FIELDS),
                n_stations=int(station_loc["n_stations"]),
                n_strain_entries=int(station_loc["n_strain_entries"]),
            )
            names = [str(name) for name in station_loc["names"]]
            max_len = max(len(name.encode("ascii")) for name in names)
            st_grp.create_dataset(
                "names",
                data=np.asarray([name.encode("ascii") for name in names], dtype=f"S{max_len}"),
                compression=None,
            )
            for ds_name in (
                "coords",
                "allow_pml",
                "canonical_cell_ids",
                "canonical_xi",
                "canonical_weights",
                "strain_station_index",
                "strain_cell_ids",
                "strain_xi",
                "strain_weights",
                "strain_grad_weights",
                "strain_cell_centroids",
                "strain_vp_m_s",
                "strain_vs_m_s",
                "strain_density_kg_m3",
            ):
                st_grp.create_dataset(ds_name, data=station_loc[ds_name], compression=None)
            config_file.create_group("domain").attrs.update(
                xmin=0.0, xmax=lx_m, ymin=0.0, ymax=ly_m, zmin=0.0, zmax=lz_m
            )
            source = config_file.create_group("source")
            source.attrs.update(x=0.0, y=0.0, z=0.0)
            source.create_dataset(
                "stf_t", data=np.array([0.0], dtype=np.float64), compression=None
            )
            source.create_dataset(
                "stf_values", data=np.array([0.0], dtype=np.float64), compression=None
            )
            cells_grp = source.create_group("cells")
            cells_grp.create_dataset(
                "cell_ids", data=np.array([0], dtype=np.int64), compression=None
            )
            cells_grp.create_dataset(
                "weights", data=np.zeros((1, ngll**3), dtype=np.float64), compression=None
            )

        # Write the single-rank geometry and nodal material fields.
        with h5py.File(work_dir / "partitions" / "partition_0.h5", "w") as part_file:
            part_file.create_group("partition").create_dataset(
                "local_cell_ids", data=np.arange(n_cells, dtype=np.int64), compression=None
            )
            part_file.create_group("partition/exchange")
            field = part_file.create_group("field/cell")
            field.attrs["n_rank_node"] = n_unique_nodes
            field.create_dataset("mass", data=mass_cell, compression=None)
            field.create_dataset("jacobian", data=np.full(shape, jacobian_val), compression=None)
            field.create_dataset("density", data=rho_arr, compression=None)
            field.create_dataset("vp", data=vp_arr, compression=None)
            field.create_dataset("vs", data=vs_arr, compression=None)
            field.create_dataset(
                "mu", data=np.broadcast_to(mu_cell[:, None, None, None], shape), compression=None
            )
            field.create_dataset(
                "lambda",
                data=np.broadcast_to(lam_cell[:, None, None, None], shape),
                compression=None,
            )
            field.create_dataset("damping", data=np.zeros(shape), compression=None)
            field.create_dataset(
                "dxi_dx",
                data=np.broadcast_to(dxi_dx_cell[None, None, None, None, :, :], shape + (3, 3)),
                compression=None,
            )
            field.create_dataset("coords", data=coords, compression=None)
            field.create_dataset("local_cell2global_node", data=node_ids, compression=None)
            field.create_dataset("local_cell2rank_node", data=node_ids, compression=None)
            field.create_dataset("tau_sigma", data=tau_sigma_arr, compression=None)
            field.create_dataset("tau_epsilon_mu", data=tau_emu_arr, compression=None)
            field.create_dataset("tau_epsilon_kappa", data=tau_eka_arr, compression=None)
            if cpml_fields is not None:
                for name, values in cpml_fields.items():
                    field.create_dataset(name, data=values, compression=None)

        # A local socket transfers the initial and final state without checkpoint or snapshot files.
        parent, child = socket.socketpair()
        command = [str(solver_path), str(child.fileno())]
        if stations_only:
            command.append("--stations-only")
        with (
            parent,
            child,
            subprocess.Popen(command, cwd=work_dir, pass_fds=(child.fileno(),)) as process,
        ):
            child.close()
            for field in initial_state:
                parent.sendall(np.ascontiguousarray(field, dtype=np.float64))
            parent.shutdown(socket.SHUT_WR)

            def receive(*shape):
                values = np.empty(shape, dtype=np.float64)
                remaining = memoryview(values).cast("B")
                while remaining:
                    received = parent.recv_into(remaining)
                    if not received:
                        raise RuntimeError("Incomplete final diagnostic field")
                    remaining = remaining[received:]
                return values

            diagnostics = (
                ()
                if stations_only
                else (
                    receive(n_unique_nodes, 3),
                    receive(n_unique_nodes, 3),
                    receive(n_local_total, 6),
                    receive(n_local_total, 6),
                    receive(n_local_total),
                )
            )
            if process.wait():
                raise RuntimeError("Interface solver failed")
        if set((work_dir / "output").iterdir()) != {work_dir / "output/stations.h5"}:
            raise RuntimeError("Expected only stations.h5")
        if archive is not None:
            import shutil

            archive.mkdir(parents=True, exist_ok=True)
            shutil.copy(work_dir / "output/stations.h5", archive)
            print("input bytes", sum(path.stat().st_size for path in work_dir.glob("**/*.h5")))
        station_data = load_station_output(work_dir / "output")
    return (*diagnostics, station_data)


def run_mode(
    incident_mode: str,
    *,
    backend: str = "auto",
    angle_deg: float = 25.0,
    f0_hz: float = 2.0,
    bandwidth_fraction: float = 0.085,
) -> bool:
    resolved_backend, solver_path = _resolve_solver(backend)
    order = 5
    ngll = order + 1
    lx_m = 90000.0
    x_interface_m = 0.5 * lx_m
    x_center_m = 25000.0
    omega_0 = 2.0 * np.pi * f0_hz
    mu1_0, lam1_0, _ = MEDIUM1.complex_moduli(omega_0)
    c1_0 = float(
        np.real(
            np.sqrt((lam1_0 + 2.0 * mu1_0) / MEDIUM1.density_kg_m3)
            if incident_mode == "P"
            else np.sqrt(mu1_0 / MEDIUM1.density_kg_m3)
        )
    )
    ky_tangential = (omega_0 / c1_0) * math.sin(math.radians(angle_deg))
    ly_m = 2.0 * np.pi / ky_tangential
    nx_elements, ny_elements, nz_elements = 180, 8, 2
    dx_elem = lx_m / nx_elements
    dy_elem = ly_m / ny_elements
    dz_elem = dx_elem
    lz_m = nz_elements * dz_elem

    solver_dt_s = 0.002
    final_time_s = 8.6 if incident_mode == "P" else 14.5
    n_intervals = round(final_time_s / solver_dt_s)
    final_step = n_intervals
    station_stride = 10

    gll_points = gll_quadrature_points(order)
    quad_weights = gll_weights(gll_points, order)
    min_spacing = min(dx_elem, dy_elem, dz_elem) * 0.5 * float(np.min(np.diff(gll_points)))
    cfl_number = solver_dt_s * max(MEDIUM1.vp_ref_m_s, MEDIUM2.vp_ref_m_s) / min_spacing
    if cfl_number >= 0.50:
        raise ValueError(f"CFL {cfl_number:.3f} >= 0.50")

    half_x, half_y, half_z = 0.5 * dx_elem, 0.5 * dy_elem, 0.5 * dz_elem
    jacobian_val = half_x * half_y * half_z
    dxi_dx_cell = np.diag([1.0 / half_x, 1.0 / half_y, 1.0 / half_z])
    weight_3d = np.einsum("i,j,k->ijk", quad_weights, quad_weights, quad_weights)

    nx_nodes = nx_elements * order + 1
    ny_nodes = ny_elements * order
    nz_nodes = nz_elements * order
    n_unique_nodes = nx_nodes * ny_nodes * nz_nodes
    n_cells = nx_elements * ny_elements * nz_elements

    ix_grid, iy_grid, iz_grid = np.meshgrid(
        np.arange(nx_elements), np.arange(ny_elements), np.arange(nz_elements), indexing="ij"
    )
    cell_ix, cell_iy, cell_iz = ix_grid.ravel(), iy_grid.ravel(), iz_grid.ravel()
    gll_i, gll_j, gll_k = np.meshgrid(
        np.arange(ngll), np.arange(ngll), np.arange(ngll), indexing="ij"
    )

    coords = np.empty((n_cells, ngll, ngll, ngll, 3), dtype=np.float64)
    coords[..., 0] = (
        2.0 * cell_ix[:, None, None, None] + gll_points[gll_i][None, ...] + 1.0
    ) * half_x
    coords[..., 1] = (
        2.0 * cell_iy[:, None, None, None] + gll_points[gll_j][None, ...] + 1.0
    ) * half_y
    coords[..., 2] = (
        2.0 * cell_iz[:, None, None, None] + gll_points[gll_k][None, ...] + 1.0
    ) * half_z

    global_i = cell_ix[:, None, None, None] * order + gll_i[None, ...]
    global_j = (cell_iy[:, None, None, None] * order + gll_j[None, ...]) % ny_nodes
    global_k = (cell_iz[:, None, None, None] * order + gll_k[None, ...]) % nz_nodes
    node_ids = ((global_i * ny_nodes + global_j) * nz_nodes + global_k).astype(np.int32)

    unique_coords = np.empty((n_unique_nodes, 3), dtype=np.float64)
    unique_coords[node_ids.ravel()] = coords.reshape(-1, 3)

    is_right = cell_ix >= (nx_elements // 2)
    sls1 = MEDIUM1.sls_parameters()
    sls2 = MEDIUM2.sls_parameters()
    tau_sig_1, tau_emu_1, tau_eka_1, _, _, mu_u1, lam_u1, _ = sls1
    tau_sig_2, tau_emu_2, tau_eka_2, _, _, mu_u2, lam_u2, _ = sls2

    vp_cell = np.where(is_right, MEDIUM2.vp_ref_m_s, MEDIUM1.vp_ref_m_s)
    vs_cell = np.where(is_right, MEDIUM2.vs_ref_m_s, MEDIUM1.vs_ref_m_s)
    rho_cell = np.where(is_right, MEDIUM2.density_kg_m3, MEDIUM1.density_kg_m3)
    mu_cell = np.where(is_right, mu_u2, mu_u1)
    lam_cell = np.where(is_right, lam_u2, lam_u1)

    shape = (n_cells, ngll, ngll, ngll)
    vp_arr = np.broadcast_to(vp_cell[:, None, None, None], shape).copy()
    vs_arr = np.broadcast_to(vs_cell[:, None, None, None], shape).copy()
    rho_arr = np.broadcast_to(rho_cell[:, None, None, None], shape).copy()
    mass_cell = rho_arr * jacobian_val * weight_3d[None, :, :, :]

    tau_sigma_arr = np.broadcast_to(
        np.where(
            is_right[:, None, None, None, None],
            tau_sig_2[None, None, None, None, :],
            tau_sig_1[None, None, None, None, :],
        ),
        shape + (3,),
    ).copy()
    tau_emu_arr = np.broadcast_to(
        np.where(
            is_right[:, None, None, None, None],
            tau_emu_2[None, None, None, None, :],
            tau_emu_1[None, None, None, None, :],
        ),
        shape + (3,),
    ).copy()
    tau_eka_arr = np.broadcast_to(
        np.where(
            is_right[:, None, None, None, None],
            tau_eka_2[None, None, None, None, :],
            tau_eka_1[None, None, None, None, :],
        ),
        shape + (3,),
    ).copy()

    # Locate stations at element y/z centers so INTERFACE touches exactly 2 elements.
    station_y_m = 0.5 * dy_elem
    station_z_m = 0.5 * dz_elem
    station_specs = [
        {"name": "LEFT", "x_m": x_interface_m - 2000.0, "y_m": station_y_m, "z_m": station_z_m},
        {"name": "INTERFACE", "x_m": x_interface_m, "y_m": station_y_m, "z_m": station_z_m},
        {"name": "RIGHT", "x_m": x_interface_m + 2000.0, "y_m": station_y_m, "z_m": station_z_m},
    ]
    station_loc = locate_stations(station_specs, coords, vp_arr, vs_arr, rho_arr, order)

    # Evaluate exact initial state at unique nodes (for u, v, a) and element-local nodes (for SLS).
    left_nodes = unique_coords[:, 0] < x_interface_m
    init_disp = np.zeros((n_unique_nodes, 3), dtype=np.float64)
    init_vel = np.zeros((n_unique_nodes, 3), dtype=np.float64)
    init_acc = np.zeros((n_unique_nodes, 3), dtype=np.float64)
    for side, mask in ((1, left_nodes), (2, ~left_nodes)):
        if np.any(mask):
            fields = _evaluate_packet_on_side_xy(
                incident_mode=incident_mode,
                side=side,
                coords=unique_coords[mask],
                time_s=0.0,
                x_interface_m=x_interface_m,
                x_center_m=x_center_m,
                f0_hz=f0_hz,
                angle_deg=angle_deg,
                bandwidth_fraction=bandwidth_fraction,
                medium1=MEDIUM1,
                medium2=MEDIUM2,
            )
            init_disp[mask] = fields["displacement"]
            init_vel[mask] = fields["velocity"]
            init_acc[mask] = fields["acceleration"]

    # Check negligible initial leakage at x=0 and x=x_int.
    peak_init = float(np.max(np.abs(init_disp)))
    if float(np.max(np.abs(init_disp[unique_coords[:, 0] < 1.0e-6]))) / peak_init > 1.0e-6:
        raise ValueError("Initial wave packet leaks onto x=0 boundary")
    if (
        float(np.max(np.abs(init_disp[np.abs(unique_coords[:, 0] - x_interface_m) < 1.0e-6])))
        / peak_init
        > 1.0e-6
    ):
        raise ValueError("Initial wave packet leaks onto interface")

    n_local_total = n_cells * ngll**3
    init_rmemory = np.zeros((n_local_total, 3, 6), dtype=np.float64)
    init_strain_old = np.zeros((n_local_total, 6), dtype=np.float64)
    left_cells = ~is_right
    flat_coords = coords.reshape(n_cells, ngll**3, 3)
    for side, cell_mask in ((1, left_cells), (2, is_right)):
        side_coords = flat_coords[cell_mask].reshape(-1, 3)
        fields = _evaluate_packet_on_side_xy(
            incident_mode=incident_mode,
            side=side,
            coords=side_coords,
            time_s=0.0,
            x_interface_m=x_interface_m,
            x_center_m=x_center_m,
            f0_hz=f0_hz,
            angle_deg=angle_deg,
            bandwidth_fraction=bandwidth_fraction,
            medium1=MEDIUM1,
            medium2=MEDIUM2,
        )
        node_mask = np.repeat(cell_mask, ngll**3)
        init_rmemory[node_mask] = fields["rmemory_sls"]
        init_strain_old[node_mask] = fields["sls_strain_old"]

    sem_disp, sem_vel, sem_strain, sem_stress, sem_pressure, station_data = propagate(
        solver_path,
        f"visco_interface_{incident_mode}",
        order,
        (nx_elements, ny_elements, nz_elements),
        (lx_m, ly_m, lz_m),
        solver_dt_s,
        final_step,
        station_stride,
        station_loc,
        coords,
        node_ids,
        mass_cell,
        jacobian_val,
        dxi_dx_cell,
        rho_arr,
        vp_arr,
        vs_arr,
        mu_cell,
        lam_cell,
        (tau_sigma_arr, tau_emu_arr, tau_eka_arr),
        (init_disp, init_vel, init_acc, init_rmemory, init_strain_old),
    )
    elapsed_time_s = final_step * solver_dt_s

    # Compare full-domain wavefield against exact complex-wavenumber Zoeppritz integral.
    ref_disp = np.zeros_like(sem_disp)
    ref_vel = np.zeros_like(sem_vel)
    for side, mask in ((1, left_nodes), (2, ~left_nodes)):
        fields = _evaluate_packet_on_side_xy(
            incident_mode=incident_mode,
            side=side,
            coords=unique_coords[mask],
            time_s=elapsed_time_s,
            x_interface_m=x_interface_m,
            x_center_m=x_center_m,
            f0_hz=f0_hz,
            angle_deg=angle_deg,
            bandwidth_fraction=bandwidth_fraction,
            medium1=MEDIUM1,
            medium2=MEDIUM2,
        )
        ref_disp[mask] = fields["displacement"]
        ref_vel[mask] = fields["velocity"]

    ref_strain = np.zeros_like(sem_strain)
    ref_stress = np.zeros_like(sem_stress)
    ref_pressure = np.zeros_like(sem_pressure)
    elastic_trial = np.zeros_like(sem_stress)
    for side, cell_mask in ((1, left_cells), (2, is_right)):
        side_coords = flat_coords[cell_mask].reshape(-1, 3)
        fields = _evaluate_packet_on_side_xy(
            incident_mode=incident_mode,
            side=side,
            coords=side_coords,
            time_s=elapsed_time_s,
            x_interface_m=x_interface_m,
            x_center_m=x_center_m,
            f0_hz=f0_hz,
            angle_deg=angle_deg,
            bandwidth_fraction=bandwidth_fraction,
            medium1=MEDIUM1,
            medium2=MEDIUM2,
        )
        node_mask = np.repeat(cell_mask, ngll**3)
        ref_strain[node_mask] = fields["strain"]
        ref_stress[node_mask] = fields["stress"]
        ref_pressure[node_mask] = fields["pressure"]
        elastic_trial[node_mask] = fields["elastic_trial_stress"]

    all_passed = True
    print(
        f"=== visco-interface mode={incident_mode} angle={angle_deg:g} backend={resolved_backend} t={elapsed_time_s:.3f} s ==="
    )
    checks = [
        ("displacement", sem_disp, ref_disp, 0.02),
        ("velocity", sem_vel, ref_vel, 0.02),
        ("strain", sem_strain, ref_strain, 0.02),
        ("stress", sem_stress, ref_stress, 0.02),
    ]
    if incident_mode != "SH":
        checks.append(("pressure", sem_pressure, ref_pressure, 0.02))
    for name, measured, exact, limit in checks:
        err = _relative_l2(measured, exact)
        ok = np.all(np.isfinite(measured)) and err <= limit
        all_passed = all_passed and ok
        print(f"  {name:>18} rel_l2={err:.4e} (limit {limit:.3f}) {'PASS' if ok else 'FAIL'}")

    # Confirm active SLS memory subtraction (anelastic stress differs from elastic trial stress).
    mem_diff = _relative_l2(sem_stress, elastic_trial)
    ok = mem_diff > 0.02
    all_passed = all_passed and ok
    print(
        f"  {'sls_vs_elastic':>18} rel_l2={mem_diff:.4e} (min   0.020) {'PASS' if ok else 'FAIL'}"
    )

    # Interface station continuity & jump checks.
    strain_station_idx = np.asarray(station_data["strain_station_index"], dtype=np.int32)
    centroids = np.asarray(station_data["strain_cell_centroid"], dtype=np.float64)
    iface_entries = np.flatnonzero(strain_station_idx == 1)
    if iface_entries.size != 2:
        raise RuntimeError(
            f"Expected 2 incident elements at INTERFACE station, got {iface_entries.size}"
        )
    if centroids[iface_entries[0], 0] < centroids[iface_entries[1], 0]:
        left_entry, right_entry = int(iface_entries[0]), int(iface_entries[1])
    else:
        left_entry, right_entry = int(iface_entries[1]), int(iface_entries[0])

    st_stress = np.asarray(station_data["stress"], dtype=np.float64)
    st_strain = np.asarray(station_data["strain"], dtype=np.float64)
    traction_indices = [0, 3, 4]  # sigma_xx, sigma_xy, sigma_xz
    traction_left = st_stress[:, left_entry, traction_indices]
    traction_right = st_stress[:, right_entry, traction_indices]
    traction_cont = _relative_l2(traction_left, traction_right)
    ok = traction_cont <= 0.02
    all_passed = all_passed and ok
    print(
        f"  {'iface_traction':>18} rel_l2={traction_cont:.4e} (limit 0.020) {'PASS' if ok else 'FAIL'}"
    )

    jump_comp = {"P": 0, "SV": 3, "SH": 4}[incident_mode]
    strain_jump = _relative_l2(
        st_strain[:, left_entry, jump_comp], st_strain[:, right_entry, jump_comp]
    )
    ok = strain_jump > 0.05
    all_passed = all_passed and ok
    print(
        f"  {'iface_strain_jump':>18} rel_l2={strain_jump:.4e} (min   0.050) {'PASS' if ok else 'FAIL'}"
    )

    # Mass-weighted projection of reflected/transmitted/converted Zoeppritz mode amplitudes.
    global_mass = np.zeros(n_unique_nodes, dtype=np.float64)
    np.add.at(global_mass, node_ids.ravel(), mass_cell.ravel())
    side_specs = (
        [(1, left_nodes, ("inc", "r_sh")), (2, ~left_nodes, ("t_sh",))]
        if incident_mode == "SH"
        else [(1, left_nodes, ("inc", "r_p", "r_s")), (2, ~left_nodes, ("t_p", "t_s"))]
    )
    for side, mask, mode_labels in side_specs:
        basis_list = []
        for label in mode_labels:
            mode_disp = _evaluate_packet_on_side_xy(
                incident_mode=incident_mode,
                side=side,
                coords=unique_coords[mask],
                time_s=elapsed_time_s,
                x_interface_m=x_interface_m,
                x_center_m=x_center_m,
                f0_hz=f0_hz,
                angle_deg=angle_deg,
                bandwidth_fraction=bandwidth_fraction,
                medium1=MEDIUM1,
                medium2=MEDIUM2,
                mode_filter=label,
            )["displacement"]
            basis_list.append(mode_disp)
        weights = global_mass[mask, None]
        n_modes = len(basis_list)
        gram = np.zeros((n_modes, n_modes), dtype=np.float64)
        rhs = np.zeros(n_modes, dtype=np.float64)
        sem_side = sem_disp[mask]
        for row_idx in range(n_modes):
            rhs[row_idx] = float(np.sum(weights * basis_list[row_idx] * sem_side))
            for col_idx in range(n_modes):
                gram[row_idx, col_idx] = float(
                    np.sum(weights * basis_list[row_idx] * basis_list[col_idx])
                )
        ratios = np.linalg.solve(gram, rhs)
        for label, ratio in zip(mode_labels, ratios):
            if label == "inc":
                continue
            amp_err = abs(float(ratio) - 1.0)
            ok = amp_err <= 0.02
            all_passed = all_passed and ok
            print(
                f"  {'coeff_' + label:>18} ratio={ratio:.6f} err={amp_err:.4e} "
                f"(limit 0.020) {'PASS' if ok else 'FAIL'}"
            )

    print(f"  MODE {incident_mode}: {'PASS' if all_passed else 'FAIL'}")
    return all_passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("P", "SV", "SH", "both", "all"), default="all")
    parser.add_argument("--angles", nargs="+", type=float, default=[15, 20, 25])
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    modes = {"both": ("P", "SH"), "all": ("P", "SV", "SH")}.get(args.mode, (args.mode,))
    passed = True
    for angle in args.angles:
        for mode in modes:
            passed &= run_mode(mode, backend=args.backend, angle_deg=angle)
    print(f"VERDICT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
