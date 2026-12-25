#!/usr/bin/env python3
"""Finite-Q propagation validation against the analytical SLS Green function."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from examples._shared.sem_output import (
    find_station_index,
    load_station_output,
    load_wavefield_at_points,
)

AMPLITUDE_RELATIVE_ERROR_LIMIT = 0.12
PHASE_ERROR_LIMIT_RAD = 0.11
LONGITUDINAL_AMPLITUDE_RELATIVE_ERROR_LIMIT = 0.10
LONGITUDINAL_PHASE_ERROR_LIMIT_RAD = 0.10
SLS_WAVEFORM_RELATIVE_L2_LIMIT = 0.02
SLS_WAVEFORM_CORRELATION_MIN = 0.999
SLS_WAVEFORM_SCALE_MIN = 0.98
SLS_WAVEFORM_SCALE_MAX = 1.02


@dataclass(frozen=True)
class TransferError:
    """Amplitude and phase errors for one frequency."""

    amplitude_relative_error: float
    phase_error_rad: float
    passed: bool


@dataclass(frozen=True)
class FrequencyResult:
    """Measured and analytical propagation transfer at one frequency."""

    frequency_hz: float
    measured: complex
    expected: complex
    error: TransferError


def _sls_modulus_ratio(
    angular_frequency_rad_s: float, tau_sigma_s: np.ndarray, tau_epsilon_s: np.ndarray
) -> complex:
    """Return relaxed/unrelaxed modulus ratio for the SPECFEM SLS convention."""
    tau_ratio = tau_epsilon_s / tau_sigma_s
    weights = (tau_ratio - 1.0) / np.sum(tau_ratio)
    return complex(1.0 - np.sum(weights / (1.0 + 1j * angular_frequency_rad_s * tau_sigma_s)))


def _transverse_green(
    distance_m: float,
    angular_frequency_rad_s: float,
    density_kg_m3: float,
    shear_modulus_pa: complex,
    bulk_modulus_pa: complex,
) -> complex:
    """Frequency-domain transverse point-force Green function on the ray axis."""
    longitudinal_modulus_pa = bulk_modulus_pa + 4.0 * shear_modulus_pa / 3.0
    shear_wavenumber = angular_frequency_rad_s * np.sqrt(density_kg_m3 / shear_modulus_pa)
    pressure_wavenumber = angular_frequency_rad_s * np.sqrt(
        density_kg_m3 / longitudinal_modulus_pa
    )

    shear_exponential = np.exp(-1j * shear_wavenumber * distance_m)
    pressure_exponential = np.exp(-1j * pressure_wavenumber * distance_m)
    far_field = shear_wavenumber**2 * shear_exponential / distance_m
    near_field = (
        shear_exponential * (-1j * shear_wavenumber * distance_m - 1.0)
        - pressure_exponential * (-1j * pressure_wavenumber * distance_m - 1.0)
    ) / distance_m**3
    return complex((far_field + near_field) / (density_kg_m3 * angular_frequency_rad_s**2))


def analytical_relative_transfer(
    *,
    frequency_hz: float,
    near_distance_m: float,
    far_distance_m: float,
    density_kg_m3: float,
    shear_modulus_unrelaxed_pa: float,
    bulk_modulus_unrelaxed_pa: float,
    tau_sigma_s: np.ndarray,
    tau_epsilon_mu_s: np.ndarray,
) -> complex:
    """Return (finite-Q far/near transfer) / (elastic far/near transfer)."""
    angular_frequency_rad_s = 2.0 * np.pi * frequency_hz
    modulus_ratio = _sls_modulus_ratio(
        angular_frequency_rad_s,
        np.asarray(tau_sigma_s, dtype=np.float64),
        np.asarray(tau_epsilon_mu_s, dtype=np.float64),
    )
    viscoelastic_shear_modulus = shear_modulus_unrelaxed_pa * modulus_ratio

    def propagation_transfer(shear_modulus_pa: complex) -> complex:
        near_green = _transverse_green(
            near_distance_m,
            angular_frequency_rad_s,
            density_kg_m3,
            shear_modulus_pa,
            bulk_modulus_unrelaxed_pa,
        )
        far_green = _transverse_green(
            far_distance_m,
            angular_frequency_rad_s,
            density_kg_m3,
            shear_modulus_pa,
            bulk_modulus_unrelaxed_pa,
        )
        return far_green / near_green

    return propagation_transfer(viscoelastic_shear_modulus) / propagation_transfer(
        complex(shear_modulus_unrelaxed_pa)
    )


def _longitudinal_green(
    distance_m: float,
    angular_frequency_rad_s: float,
    density_kg_m3: float,
    shear_modulus_pa: complex,
    bulk_modulus_pa: complex,
) -> complex:
    """Frequency-domain axial point-force Green function on the ray axis."""
    longitudinal_modulus_pa = bulk_modulus_pa + 4.0 * shear_modulus_pa / 3.0
    shear_wavenumber = angular_frequency_rad_s * np.sqrt(density_kg_m3 / shear_modulus_pa)
    pressure_wavenumber = angular_frequency_rad_s * np.sqrt(
        density_kg_m3 / longitudinal_modulus_pa
    )

    shear_exponential = np.exp(-1j * shear_wavenumber * distance_m)
    pressure_exponential = np.exp(-1j * pressure_wavenumber * distance_m)
    far_field = pressure_wavenumber**2 * pressure_exponential / distance_m
    near_field = (
        2.0
        * (
            shear_exponential * (1.0 + 1j * shear_wavenumber * distance_m)
            - pressure_exponential * (1.0 + 1j * pressure_wavenumber * distance_m)
        )
        / distance_m**3
    )
    return complex((far_field + near_field) / (density_kg_m3 * angular_frequency_rad_s**2))


def analytical_longitudinal_relative_transfer(
    *,
    frequency_hz: float,
    near_distance_m: float,
    far_distance_m: float,
    density_kg_m3: float,
    shear_modulus_unrelaxed_pa: float,
    bulk_modulus_unrelaxed_pa: float,
    tau_sigma_s: np.ndarray,
    tau_epsilon_kappa_s: np.ndarray,
    elastic_bulk_modulus_pa: float | None = None,
) -> complex:
    """Return (finite-Q bulk far/near transfer) / (elastic far/near transfer)."""
    angular_frequency_rad_s = 2.0 * np.pi * frequency_hz
    modulus_ratio = _sls_modulus_ratio(
        angular_frequency_rad_s,
        np.asarray(tau_sigma_s, dtype=np.float64),
        np.asarray(tau_epsilon_kappa_s, dtype=np.float64),
    )
    viscoelastic_bulk_modulus = bulk_modulus_unrelaxed_pa * modulus_ratio
    reference_elastic_bulk_modulus = (
        bulk_modulus_unrelaxed_pa if elastic_bulk_modulus_pa is None else elastic_bulk_modulus_pa
    )

    def propagation_transfer(bulk_modulus_pa: complex) -> complex:
        near_green = _longitudinal_green(
            near_distance_m,
            angular_frequency_rad_s,
            density_kg_m3,
            complex(shear_modulus_unrelaxed_pa),
            bulk_modulus_pa,
        )
        far_green = _longitudinal_green(
            far_distance_m,
            angular_frequency_rad_s,
            density_kg_m3,
            complex(shear_modulus_unrelaxed_pa),
            bulk_modulus_pa,
        )
        return far_green / near_green

    return propagation_transfer(viscoelastic_bulk_modulus) / propagation_transfer(
        complex(reference_elastic_bulk_modulus)
    )


def analytical_coupled_relative_transfer(
    *,
    frequency_hz: float,
    near_distance_m: float,
    far_distance_m: float,
    density_kg_m3: float,
    shear_modulus_unrelaxed_pa: float,
    bulk_modulus_unrelaxed_pa: float,
    tau_sigma_s: np.ndarray,
    tau_epsilon_mu_s: np.ndarray,
    tau_epsilon_kappa_s: np.ndarray,
    mode: str,
    elastic_shear_modulus_pa: float | None = None,
    elastic_bulk_modulus_pa: float | None = None,
) -> complex:
    """Return coupled finite-(Q_mu, Q_kappa) far/near transfer relative to elastic."""
    if mode not in ("shear", "longitudinal"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'shear' or 'longitudinal')")
    angular_frequency_rad_s = 2.0 * np.pi * frequency_hz
    tau_sigma_array = np.asarray(tau_sigma_s, dtype=np.float64)
    shear_ratio = _sls_modulus_ratio(
        angular_frequency_rad_s, tau_sigma_array, np.asarray(tau_epsilon_mu_s, dtype=np.float64)
    )
    bulk_ratio = _sls_modulus_ratio(
        angular_frequency_rad_s, tau_sigma_array, np.asarray(tau_epsilon_kappa_s, dtype=np.float64)
    )
    viscoelastic_shear_modulus = shear_modulus_unrelaxed_pa * shear_ratio
    viscoelastic_bulk_modulus = bulk_modulus_unrelaxed_pa * bulk_ratio
    reference_shear = (
        shear_modulus_unrelaxed_pa
        if elastic_shear_modulus_pa is None
        else elastic_shear_modulus_pa
    )
    reference_bulk = (
        bulk_modulus_unrelaxed_pa if elastic_bulk_modulus_pa is None else elastic_bulk_modulus_pa
    )
    green_fn = _transverse_green if mode == "shear" else _longitudinal_green

    def propagation_transfer(shear_modulus_pa: complex, bulk_modulus_pa: complex) -> complex:
        near_green = green_fn(
            near_distance_m,
            angular_frequency_rad_s,
            density_kg_m3,
            shear_modulus_pa,
            bulk_modulus_pa,
        )
        far_green = green_fn(
            far_distance_m,
            angular_frequency_rad_s,
            density_kg_m3,
            shear_modulus_pa,
            bulk_modulus_pa,
        )
        return far_green / near_green

    return propagation_transfer(
        viscoelastic_shear_modulus, viscoelastic_bulk_modulus
    ) / propagation_transfer(complex(reference_shear), complex(reference_bulk))


def evaluate_transfer_error(
    measured: complex,
    expected: complex,
    *,
    amplitude_limit: float = AMPLITUDE_RELATIVE_ERROR_LIMIT,
    phase_limit_rad: float = PHASE_ERROR_LIMIT_RAD,
) -> TransferError:
    """Evaluate finite-Q amplitude attenuation and phase-dispersion gates."""
    amplitude_relative_error = abs(abs(measured) / abs(expected) - 1.0)
    phase_error_rad = abs(float(np.angle(measured / expected)))
    passed = amplitude_relative_error <= amplitude_limit and phase_error_rad <= phase_limit_rad
    return TransferError(amplitude_relative_error, phase_error_rad, passed)


def evaluate_sls_waveform_gate(relative_l2: float, scale: float, correlation: float) -> bool:
    """Evaluate the full-waveform SLS acceptance gate against independent references."""
    return (
        relative_l2 <= SLS_WAVEFORM_RELATIVE_L2_LIMIT
        and SLS_WAVEFORM_SCALE_MIN <= scale <= SLS_WAVEFORM_SCALE_MAX
        and correlation >= SLS_WAVEFORM_CORRELATION_MIN
    )


def load_receiver_signals(
    record_dir: str | Path, *, receiver_xyz_m: np.ndarray, component: int, solver_dt_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Load displacement at physical coordinates from stations.h5 or wavefield records."""
    record_path = Path(record_dir)
    if (record_path / "stations.h5").is_file():
        station_data = load_station_output(record_path)
        targets = np.asarray(receiver_xyz_m, dtype=np.float64)
        if targets.ndim == 1:
            targets = targets[None, :]
        try:
            indices = [
                find_station_index(station_data, target, tolerance_m=10.0) for target in targets
            ]
        except ValueError:
            pass
        else:
            displacement = np.asarray(station_data["displacement"], dtype=np.float64)
            signals = displacement[:, indices, component].T
            return np.asarray(station_data["time_s"], dtype=np.float64), signals

    steps, _actual_coords, values = load_wavefield_at_points(
        record_path, receiver_xyz_m, field="displacement"
    )
    signals = np.asarray(values[:, :, component], dtype=np.float64).T
    return np.asarray(steps, dtype=np.float64) * solver_dt_s, signals


def _uniform_scalar(dataset: h5py.Dataset, name: str) -> float:
    values = np.asarray(dataset, dtype=np.float64)
    value = float(np.median(values))
    if not np.allclose(values, value, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError(f"{name} must be uniform for the analytical propagation check")
    return value


def _uniform_mechanisms(dataset: h5py.Dataset, name: str) -> np.ndarray:
    values = np.asarray(dataset, dtype=np.float64)
    mechanisms = values.reshape(-1, values.shape[-1])
    if not np.allclose(mechanisms, mechanisms[0], rtol=1.0e-12, atol=1.0e-12):
        raise ValueError(f"{name} must be uniform for the analytical propagation check")
    return mechanisms[0]


def _windowed_transfer(
    time_s: np.ndarray,
    signals: np.ndarray,
    frequency_hz: float,
    arrival_centers_s: np.ndarray,
    window_half_width_s: float,
) -> complex:
    spectra = []
    fourier_weight = np.exp(-2j * np.pi * frequency_hz * time_s)
    for signal, center_s in zip(signals, arrival_centers_s):
        offset = time_s - center_s
        window = np.where(
            np.abs(offset) <= window_half_width_s,
            0.5 * (1.0 + np.cos(np.pi * offset / window_half_width_s)),
            0.0,
        )
        spectra.append(np.dot(signal * window, fourier_weight))
    return complex(spectra[1] / spectra[0])


def validate_case(case_dir: str | Path) -> list[FrequencyResult]:
    """Validate one homogeneous finite-Q propagation example from its artifacts."""
    case_path = Path(case_dir)
    config_path = case_path / "config.h5"
    model_path = case_path / "model.h5"

    with h5py.File(config_path, "r") as config:
        solver_dt_s = float(config["simulation"].attrs["solver_dt"])
        source_xyz_m = np.array(
            [config["source"].attrs[axis] for axis in ("x", "y", "z")], dtype=np.float64
        )
        source_time_s = np.asarray(config["source/stf_t"], dtype=np.float64)
        source_values = np.asarray(config["source/stf_values"], dtype=np.float64)
        source_peak_time_s = float(source_time_s[np.argmax(np.abs(source_values))])

    with h5py.File(model_path, "r") as model:
        fields = model["field/cell"]
        density_kg_m3 = _uniform_scalar(fields["density"], "density")
        pressure_speed_m_s = _uniform_scalar(fields["vp"], "vp")
        shear_speed_m_s = _uniform_scalar(fields["vs"], "vs")
        shear_modulus_unrelaxed_pa = _uniform_scalar(fields["mu"], "mu")
        lambda_unrelaxed_pa = _uniform_scalar(fields["lambda"], "lambda")
        bulk_modulus_unrelaxed_pa = lambda_unrelaxed_pa + 2.0 * shear_modulus_unrelaxed_pa / 3.0
        tau_sigma_s = _uniform_mechanisms(fields["tau_sigma"], "tau_sigma")
        tau_epsilon_mu_s = _uniform_mechanisms(fields["tau_epsilon_mu"], "tau_epsilon_mu")
        tau_epsilon_kappa_s = _uniform_mechanisms(fields["tau_epsilon_kappa"], "tau_epsilon_kappa")
        reference_frequency_hz = float(fields["tau_sigma"].attrs["f0_Hz"])

    is_shear_elastic = np.allclose(tau_epsilon_mu_s, tau_sigma_s, rtol=1.0e-12, atol=1.0e-12)
    is_bulk_elastic = np.allclose(tau_epsilon_kappa_s, tau_sigma_s, rtol=1.0e-12, atol=1.0e-12)
    if is_bulk_elastic and not is_shear_elastic:
        mode = "shear"
        component = 1
        propagation_speed_m_s = shear_speed_m_s
        amplitude_limit = AMPLITUDE_RELATIVE_ERROR_LIMIT
        phase_limit_rad = PHASE_ERROR_LIMIT_RAD
    elif is_shear_elastic and not is_bulk_elastic:
        mode = "longitudinal"
        component = 0
        propagation_speed_m_s = pressure_speed_m_s
        amplitude_limit = LONGITUDINAL_AMPLITUDE_RELATIVE_ERROR_LIMIT
        phase_limit_rad = LONGITUDINAL_PHASE_ERROR_LIMIT_RAD
    else:
        raise ValueError(
            "finite-Q propagation case must isolate either finite Q_mu (elastic bulk) "
            "or finite Q_kappa (elastic shear)"
        )

    wavelength_m = propagation_speed_m_s / reference_frequency_hz
    distances_m = np.array([wavelength_m, 2.0 * wavelength_m])
    receiver_xyz_m = source_xyz_m + np.column_stack(
        [distances_m, np.zeros((2, 2), dtype=np.float64)]
    )
    elastic_time_s, elastic_signals = load_receiver_signals(
        case_path / "elastic_output",
        receiver_xyz_m=receiver_xyz_m,
        component=component,
        solver_dt_s=solver_dt_s,
    )
    viscoelastic_time_s, viscoelastic_signals = load_receiver_signals(
        case_path / "viscoelastic_output",
        receiver_xyz_m=receiver_xyz_m,
        component=component,
        solver_dt_s=solver_dt_s,
    )
    if not np.array_equal(elastic_time_s, viscoelastic_time_s):
        raise ValueError("elastic and viscoelastic record times differ")

    arrival_centers_s = source_peak_time_s + distances_m / propagation_speed_m_s
    window_half_width_s = 1.2 / reference_frequency_hz
    results = []
    for frequency_factor in (0.75, 0.875, 1.0):
        frequency_hz = frequency_factor * reference_frequency_hz
        elastic_transfer = _windowed_transfer(
            elastic_time_s, elastic_signals, frequency_hz, arrival_centers_s, window_half_width_s
        )
        viscoelastic_transfer = _windowed_transfer(
            viscoelastic_time_s,
            viscoelastic_signals,
            frequency_hz,
            arrival_centers_s,
            window_half_width_s,
        )
        measured = viscoelastic_transfer / elastic_transfer
        if mode == "shear":
            expected = analytical_relative_transfer(
                frequency_hz=frequency_hz,
                near_distance_m=distances_m[0],
                far_distance_m=distances_m[1],
                density_kg_m3=density_kg_m3,
                shear_modulus_unrelaxed_pa=shear_modulus_unrelaxed_pa,
                bulk_modulus_unrelaxed_pa=bulk_modulus_unrelaxed_pa,
                tau_sigma_s=tau_sigma_s,
                tau_epsilon_mu_s=tau_epsilon_mu_s,
            )
        else:
            expected = analytical_longitudinal_relative_transfer(
                frequency_hz=frequency_hz,
                near_distance_m=distances_m[0],
                far_distance_m=distances_m[1],
                density_kg_m3=density_kg_m3,
                shear_modulus_unrelaxed_pa=shear_modulus_unrelaxed_pa,
                bulk_modulus_unrelaxed_pa=bulk_modulus_unrelaxed_pa,
                tau_sigma_s=tau_sigma_s,
                tau_epsilon_kappa_s=tau_epsilon_kappa_s,
            )
        results.append(
            FrequencyResult(
                frequency_hz=frequency_hz,
                measured=measured,
                expected=expected,
                error=evaluate_transfer_error(
                    measured,
                    expected,
                    amplitude_limit=amplitude_limit,
                    phase_limit_rad=phase_limit_rad,
                ),
            )
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    args = parser.parse_args()

    results = validate_case(args.case_dir)
    print(
        f"{'frequency':>10} {'amp_meas':>10} {'amp_ref':>10} {'amp_err':>10} "
        f"{'phase_meas':>12} {'phase_ref':>10} {'phase_err':>10}"
    )
    for result in results:
        print(
            f"{result.frequency_hz:10.3f} {abs(result.measured):10.6f} "
            f"{abs(result.expected):10.6f} {result.error.amplitude_relative_error:10.6f} "
            f"{np.angle(result.measured):12.6f} {np.angle(result.expected):10.6f} "
            f"{result.error.phase_error_rad:10.6f}"
        )
    passed = all(result.error.passed for result in results)
    print(
        f"VERDICT: {'PASS' if passed else 'FAIL'} "
        f"(shear limits: amp <= {AMPLITUDE_RELATIVE_ERROR_LIMIT:.3f}, "
        f"phase <= {PHASE_ERROR_LIMIT_RAD:.3f} rad; "
        f"longitudinal limits: amp <= {LONGITUDINAL_AMPLITUDE_RELATIVE_ERROR_LIMIT:.3f}, "
        f"phase <= {LONGITUDINAL_PHASE_ERROR_LIMIT_RAD:.3f} rad)"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
