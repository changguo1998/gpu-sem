"""Independent continuous SLS point-force response for the finite-Q benchmarks."""

import sys
from pathlib import Path

import numpy as np

from examples._shared.finite_q_propagation import evaluate_sls_waveform_gate


def response(frequency, stress_time, strain_time):
    imaginary_frequency = 2j * np.pi * np.asarray(frequency)[..., None]
    return ((1 + imaginary_frequency * strain_time) / (1 + imaginary_frequency * stress_time)).sum(
        axis=-1
    )


def modulus(frequency, stress_time, strain_time, reference, anchor=1.0):
    return (
        reference
        * response(frequency, stress_time, strain_time)
        / response(anchor, stress_time, strain_time).real
    )


def check_material(fields):
    """Check every local node in batches, including unrelaxed bulk modulus."""
    maximum = np.zeros(2)
    for start in range(0, len(fields["mu"]), 512):
        block = slice(start, start + 512)
        stress = fields["tau_sigma"][block]
        shear = fields["mu"][block]
        bulk = fields["lambda"][block] + 2 * shear / 3
        for index, (name, reference, actual) in enumerate(
            (("mu", 24.3e9, shear), ("kappa", 35.1e9, bulk))
        ):
            strain = fields["tau_epsilon_" + name][block]
            expected = (
                reference * (strain / stress).sum(axis=-1) / response(1, stress, strain).real
            )
            maximum[index] = np.maximum(maximum[index], np.max(abs(actual / expected - 1)))
    print("Unrelaxed relative errors (mu, kappa)", maximum)
    if not np.all(maximum <= 1e-12):
        raise ValueError("Incorrect unrelaxed moduli")
    return np.stack(
        [fields[key][0, 0, 0, 0] for key in ("tau_sigma", "tau_epsilon_mu", "tau_epsilon_kappa")]
    )


def green(times, solver_dt, signal, offsets, force, padding=8, fixed=None):
    """Decompose the isotropic tensor into radial and tangential projections."""
    length = padding * len(signal)
    frequency = np.fft.rfftfreq(length, solver_dt)
    omega = 2 * np.pi * frequency[1:]
    stress, shear, bulk = times

    def slowness(frequency_hz):
        shear_modulus = modulus(frequency_hz, stress, shear, 24.3e9)
        longitudinal = modulus(frequency_hz, stress, bulk, 35.1e9) + 4 * shear_modulus / 3
        return np.sqrt(2700 / longitudinal), np.sqrt(2700 / shear_modulus)

    slow = slowness(frequency)
    radius = np.linalg.norm(offsets, axis=1)
    direction = offsets / radius[:, None]
    radial = (direction @ force)[:, None] * direction

    def argument(index):
        values = slow[index][1:]
        if fixed == index:
            values = slowness(1)[index].real + 1j * values.imag
        return (omega * values)[:, None] * radius

    pressure, shear_wave = argument(0), argument(1)
    compressional = np.exp(-1j * pressure)
    transverse = np.exp(-1j * shear_wave)
    near = (1 + 1j * shear_wave) * transverse - (1 + 1j * pressure) * compressional
    axial = pressure**2 * compressional + 2 * near
    lateral = shear_wave**2 * transverse - near
    tensor = axial[..., None] * radial + lateral[..., None] * (force - radial)
    spectrum = np.fft.rfft(signal, length)
    output = np.empty((len(spectrum), len(radius), 3), complex)
    output[1:] = tensor * (spectrum[1:] / omega**2)[:, None, None] / radius[None, :, None] ** 3
    output[0] = (
        spectrum[0]
        * (slow[1][0] ** 2 * radial + (slow[0][0] ** 2 + slow[1][0] ** 2) * (force - radial) / 2)
        / radius[:, None]
    )
    output[-1] = 0
    return np.fft.irfft(output, n=length, axis=0)[: len(signal)] / (4 * np.pi * 2700)


def seiscl(times, solver_dt, signal, offsets, force):
    directory = Path(__file__).resolve().parents[2] / "reference_solvers/SeisCL/SeisCL/analytical"
    sys.path.insert(0, str(directory))
    try:
        from viscoelastic import sls_3d
    finally:
        sys.path.pop(0)
    return sum(
        weight
        * sls_3d(5000, 3000, 2700, 1, times, solver_dt, offsets, signal, axis, "displacement", 8)
        for axis, weight in enumerate(force)
        if weight
    )


def components(values, offset, force):
    direction = offset / np.linalg.norm(offset)
    transverse = force - (direction @ force) * direction
    return values, values @ direction, values @ (transverse / np.linalg.norm(transverse))


def waveform(observed, reference):
    relative = np.linalg.norm(observed - reference) / np.linalg.norm(reference)
    scale = np.vdot(reference, observed) / np.vdot(reference, reference)
    correlation = np.corrcoef(observed.ravel(), reference.ravel())[0, 1]
    return relative, scale, correlation, evaluate_sls_waveform_gate(relative, scale, correlation)


def check_coupled(fields, source, viscoelastic):
    times = check_material(fields)
    offsets = viscoelastic["coords"] - [source.attrs[key] for key in "xyz"]
    samples = source["stf_t"][:]
    solver_dt = samples[1] - samples[0]
    indices = np.rint(viscoelastic["time_s"] / solver_dt).astype(int)
    np.testing.assert_allclose(samples[indices], viscoelastic["time_s"], atol=1e-10)
    force = np.array([0.8, 0.6, 0])
    args = times, solver_dt, source["stf_values"][:], offsets, force
    reference = seiscl(*args)[indices]
    independent = green(*args)[indices]
    passed = True
    for index, offset in enumerate(offsets):
        traces = [
            components(values[:, index], offset, force)
            for values in (viscoelastic["displacement"], reference, independent)
        ]
        for name, (observed, target, check) in zip(
            ("vector", "radial", "transverse"), zip(*traces)
        ):
            relative, scale, correlation, accepted = waveform(observed, target)
            discrepancy = np.linalg.norm(check - target) / np.linalg.norm(target)
            print(
                f"{viscoelastic['names'][index]} {name} L2={relative:.6%} scale={scale:.7f} corr={correlation:.8f} reference={discrepancy:.3e} {'PASS' if accepted else 'FAIL'}"
            )
            passed &= accepted and discrepancy <= 0.002
    return passed
