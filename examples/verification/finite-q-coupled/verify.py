#!/usr/bin/env python3
"""Verify coupled finite-(Q_mu, Q_kappa) shear+bulk dispersion, attenuation, and pressure."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.finite_q_propagation import (  # noqa: E402
    AMPLITUDE_RELATIVE_ERROR_LIMIT,
    LONGITUDINAL_AMPLITUDE_RELATIVE_ERROR_LIMIT,
    LONGITUDINAL_PHASE_ERROR_LIMIT_RAD,
    PHASE_ERROR_LIMIT_RAD,
    _sls_modulus_ratio,
    _uniform_mechanisms,
    _uniform_scalar,
    _windowed_transfer,
    analytical_coupled_relative_transfer,
    evaluate_transfer_error,
)
from examples._shared.sem_output import find_station_index, load_station_output  # noqa: E402
from examples._shared.sls_reference import check_coupled  # noqa: E402


def _windowed_spectrum(
    time_s: np.ndarray,
    signal: np.ndarray,
    frequency_hz: float,
    center_s: float,
    half_width_s: float,
) -> complex:
    offset = time_s - center_s
    window = np.where(
        np.abs(offset) <= half_width_s, 0.5 * (1.0 + np.cos(np.pi * offset / half_width_s)), 0.0
    )
    return complex(np.dot(signal * window, np.exp(-2j * np.pi * frequency_hz * time_s)))


def validate_case(case_dir: Path) -> int:
    with h5py.File(case_dir / "config.h5", "r") as config_file:
        source_xyz = np.array(
            [config_file["source"].attrs[axis] for axis in ("x", "y", "z")], dtype=np.float64
        )
        stf_time_s = np.asarray(config_file["source/stf_t"], dtype=np.float64)
        stf_values = np.asarray(config_file["source/stf_values"], dtype=np.float64)
        source_peak_time_s = float(stf_time_s[np.argmax(np.abs(stf_values))])

    with h5py.File(case_dir / "model.h5", "r") as model_file:
        fields = model_file["field/cell"]
        density_kg_m3 = _uniform_scalar(fields["density"], "density")
        vp_m_s = _uniform_scalar(fields["vp"], "vp")
        vs_m_s = _uniform_scalar(fields["vs"], "vs")
        shear_modulus_elastic = density_kg_m3 * vs_m_s**2
        bulk_modulus_elastic = density_kg_m3 * (vp_m_s**2 - 4.0 * vs_m_s**2 / 3.0)
        mu_unrelaxed = _uniform_scalar(fields["mu"], "mu")
        lambda_unrelaxed = _uniform_scalar(fields["lambda"], "lambda")
        kappa_unrelaxed = lambda_unrelaxed + 2.0 * mu_unrelaxed / 3.0
        tau_sigma = _uniform_mechanisms(fields["tau_sigma"], "tau_sigma")
        tau_eps_mu = _uniform_mechanisms(fields["tau_epsilon_mu"], "tau_epsilon_mu")
        tau_eps_kappa = _uniform_mechanisms(fields["tau_epsilon_kappa"], "tau_epsilon_kappa")
        reference_hz = float(fields["tau_sigma"].attrs["f0_Hz"])

    elastic = load_station_output(case_dir / "elastic_output")
    viscoelastic = load_station_output(case_dir / "viscoelastic_output")
    time_s = np.asarray(elastic["time_s"], dtype=np.float64)
    if not np.allclose(time_s, viscoelastic["time_s"], rtol=0.0, atol=1.0e-12):
        raise ValueError("Elastic and viscoelastic station time axes differ")

    all_passed = True
    window_half_width_s = 1.2 / reference_hz
    modes = (
        (
            "shear",
            1,
            vs_m_s,
            np.array([3000.0, 6000.0]),
            AMPLITUDE_RELATIVE_ERROR_LIMIT,
            PHASE_ERROR_LIMIT_RAD,
        ),
        (
            "longitudinal",
            0,
            vp_m_s,
            np.array([5000.0, 10000.0]),
            LONGITUDINAL_AMPLITUDE_RELATIVE_ERROR_LIMIT,
            LONGITUDINAL_PHASE_ERROR_LIMIT_RAD,
        ),
    )

    for mode, component, speed_m_s, distances_m, amp_limit, phase_limit in modes:
        receivers = source_xyz + np.column_stack([distances_m, np.zeros((2, 2))])
        e_idx = [find_station_index(elastic, pt, tolerance_m=10.0) for pt in receivers]
        v_idx = [find_station_index(viscoelastic, pt, tolerance_m=10.0) for pt in receivers]
        elastic_signals = np.asarray(elastic["displacement"], dtype=np.float64)[
            :, e_idx, component
        ].T
        visco_signals = np.asarray(viscoelastic["displacement"], dtype=np.float64)[
            :, v_idx, component
        ].T
        arrivals = source_peak_time_s + distances_m / speed_m_s
        print(f"=== coupled {mode} transfer (Q_mu=25, Q_kappa=35) ===")
        for factor in (0.75, 0.875, 1.0):
            freq_hz = factor * reference_hz
            e_tr = _windowed_transfer(
                time_s, elastic_signals, freq_hz, arrivals, window_half_width_s
            )
            v_tr = _windowed_transfer(
                time_s, visco_signals, freq_hz, arrivals, window_half_width_s
            )
            measured = v_tr / e_tr
            expected = analytical_coupled_relative_transfer(
                frequency_hz=freq_hz,
                near_distance_m=float(distances_m[0]),
                far_distance_m=float(distances_m[1]),
                density_kg_m3=density_kg_m3,
                shear_modulus_unrelaxed_pa=mu_unrelaxed,
                bulk_modulus_unrelaxed_pa=kappa_unrelaxed,
                tau_sigma_s=tau_sigma,
                tau_epsilon_mu_s=tau_eps_mu,
                tau_epsilon_kappa_s=tau_eps_kappa,
                mode=mode,
                elastic_shear_modulus_pa=shear_modulus_elastic,
                elastic_bulk_modulus_pa=bulk_modulus_elastic,
            )
            error = evaluate_transfer_error(
                measured, expected, amplitude_limit=amp_limit, phase_limit_rad=phase_limit
            )
            all_passed = all_passed and error.passed
            print(
                f"  f={freq_hz:.3f} Hz amp_err={error.amplitude_relative_error:.4f} "
                f"(lim {amp_limit:.2f}) phase_err={error.phase_error_rad:.4f} rad "
                f"(lim {phase_limit:.2f}) {'PASS' if error.passed else 'FAIL'}"
            )

    # Viscoelastic constitutive checks on station stress/pressure/divergence.
    v_stress = np.asarray(viscoelastic["stress"], dtype=np.float64)
    v_pressure = np.asarray(viscoelastic["pressure"], dtype=np.float64).reshape(v_stress.shape[:2])
    v_div = np.asarray(viscoelastic["divergence"], dtype=np.float64).reshape(v_stress.shape[:2])
    pressure_from_stress = -(v_stress[..., 0] + v_stress[..., 1] + v_stress[..., 2]) / 3.0
    pressure_consistency = float(
        np.linalg.norm(v_pressure - pressure_from_stress)
        / max(np.linalg.norm(pressure_from_stress), 1.0e-300)
    )
    ok = pressure_consistency <= 1.0e-6
    all_passed = all_passed and ok
    print("=== constitutive checks ===")
    print(
        f"  pressure == -tr(stress)/3 : rel_l2={pressure_consistency:.4e} (lim 1.0e-6) {'PASS' if ok else 'FAIL'}"
    )

    # Frequency-domain complex bulk modulus ratio at P_NEAR.
    p_near_idx = find_station_index(
        viscoelastic, source_xyz + np.array([5000.0, 0.0, 0.0]), tolerance_m=10.0
    )
    strain_station_idx = np.asarray(viscoelastic["strain_station_index"], dtype=np.int32)
    p_near_strain = int(np.flatnonzero(strain_station_idx == p_near_idx)[0])
    arrival_p_near = source_peak_time_s + 5000.0 / vp_m_s
    p_spec = _windowed_spectrum(
        time_s, v_pressure[:, p_near_strain], reference_hz, arrival_p_near, window_half_width_s
    )
    d_spec = _windowed_spectrum(
        time_s, v_div[:, p_near_strain], reference_hz, arrival_p_near, window_half_width_s
    )
    measured_kappa_ratio = p_spec / (-kappa_unrelaxed * d_spec)
    expected_kappa_ratio = _sls_modulus_ratio(2.0 * np.pi * reference_hz, tau_sigma, tau_eps_kappa)
    bulk_err = evaluate_transfer_error(
        measured_kappa_ratio, expected_kappa_ratio, amplitude_limit=0.05, phase_limit_rad=0.05
    )
    all_passed = all_passed and bulk_err.passed
    print(
        f"  kappa*(f0)/kappa_U        : amp_err={bulk_err.amplitude_relative_error:.4f} (lim 0.05) "
        f"phase_err={bulk_err.phase_error_rad:.4f} rad (lim 0.05) {'PASS' if bulk_err.passed else 'FAIL'}"
    )

    with h5py.File(case_dir / "model.h5") as model, h5py.File(case_dir / "config.h5") as config:
        print("Small-domain waveform diagnostic (waveform gate: sls-coupled-waveform)")
        check_coupled(model["field/cell"], config["source"], viscoelastic)
    print(f"VERDICT: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    return validate_case(args.case_dir)


if __name__ == "__main__":
    raise SystemExit(main())
