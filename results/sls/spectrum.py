"""Direct and transfer-function gates for the two station lines."""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from examples._shared.sem_output import load_station_output
from examples._shared.sls_reference import components, green, waveform
from results.sls.material_band import mechanism

FORCE = np.array([0.8, 0.6, 0])
OFFSETS = np.array(
    [
        distance * direction
        for direction in (np.array([1.0, 0, 0]), np.ones(3) / np.sqrt(3))
        for distance in (3000, 5000, 6000, 10000)
    ]
)
FREQUENCIES = np.arange(0.5, 3.01, 0.125)
GROUPS = {
    "coupled": (25.0, 35.0),
    "shear": (25.0, 1e9),
    "bulk": (1e9, 35.0),
    "elastic": (None, None),
}


def analytical(high, group, solver_dt=0.005, padding=8, fixed=None):
    main = 1.5 if high else 1.0
    duration = 5.5 if high else 6.0
    phase = np.pi * (main * np.arange(round(duration / solver_dt)) * solver_dt - 1.2)
    signal = 1e18 * (1 - 2 * phase**2) * np.exp(-(phase**2))
    shear, bulk = GROUPS[group]
    stress, shear_time = mechanism(shear or np.inf, 1)
    times = stress, shear_time, mechanism(bulk or np.inf, 1)[1]
    samples = green(times, solver_dt, signal, OFFSETS, FORCE, padding, fixed)
    return samples[:: round(0.01 / solver_dt)], signal[:: round(0.01 / solver_dt)]


def projections(values):
    return [components(values[:, index], offset, FORCE) for index, offset in enumerate(OFFSETS)]


def transform(frequencies, count):
    return np.exp(-2j * np.pi * frequencies[:, None] * np.arange(count) * 0.01)


def direct(high, observed, target, limit=0.02, verbose=False):
    frequencies = np.arange(200, 301) if high else np.arange(50, 201)
    matrix = transform(frequencies / 100, len(target))
    rows = []
    for index, (record, reference) in enumerate(zip(projections(observed), projections(target))):
        for name, values, exact in zip(("vector", "radial", "transverse"), record, reference):
            relative, scale, correlation, passed = waveform(values, exact)
            band = np.linalg.norm(matrix @ (values - exact)) / np.linalg.norm(matrix @ exact)
            if verbose:
                print(
                    index,
                    name,
                    relative,
                    band,
                    scale,
                    correlation,
                    passed and band <= limit and relative <= limit,
                )
            rows.append((relative, band, passed and band <= limit and relative <= limit))
    return np.array(rows)


def transfer(values, elastic, indices, screen=False):
    # Both lines use radial P (5 and 10 km) and transverse S (3 and 6 km).
    matrix = transform(FREQUENCIES, len(values))
    ratios = []
    for records in (values, elastic):
        traces = projections(records)
        spectra = []
        for offset in (0, 4):
            for near, far, component in ((1, 3, 1), (0, 2, 2)):
                pair = matrix @ np.column_stack(
                    (traces[offset + near][component], traces[offset + far][component])
                )
                if screen:
                    assert np.all(abs(pair[indices]) >= 0.05 * abs(pair).max(axis=0))
                spectra.append(pair[indices, 1] / pair[indices, 0])
        ratios.append(np.array(spectra).reshape(2, 2, -1))
    return ratios[0] / ratios[1]


def limits(high, group, values, elastic):
    indices = np.arange(12, 21) if high else np.arange(13)
    exact = transfer(values, elastic, indices, True)
    amplitude = abs(1 / abs(exact) - 1)
    phase = abs(np.angle(exact))
    fixed_speed = np.empty_like(exact)
    for mode in (0, 1):
        fixed = analytical(high, group, fixed=mode)[0]
        alternative = transfer(fixed, elastic, indices)
        fixed_speed[:, mode] = alternative[:, mode]
    dispersion = abs(np.angle(fixed_speed / exact))
    lossy = np.ones_like(amplitude, dtype=bool)
    if group == "bulk":
        lossy[:, 1] = False
    dispersive = lossy & (FREQUENCIES[indices] != 1)
    amplitude_limit = np.where(lossy, np.clip(amplitude / 4, 0.005, 0.01), 0.01)
    phase_limit = np.where(
        dispersive, np.clip(np.minimum(phase, dispersion) / 4, 0.005, 0.01), 0.01
    )
    detectable = lossy & (amplitude > 0.02)
    phased = dispersive & (phase > 0.02)
    shifted = dispersive & (dispersion > 0.02)
    controls = np.stack((detectable | phased, detectable, phased, shifted))
    alternatives = (np.ones_like(exact), exact / abs(exact), abs(exact), fixed_speed)
    rejected = np.stack(
        [
            ~compare(exact, alternative, amplitude_limit, phase_limit)[2]
            for alternative in alternatives
        ]
    )
    assert np.all(rejected[controls])
    return indices, exact, amplitude_limit, phase_limit, controls.sum(axis=(2, 3))


def compare(reference, observed, amplitude_limit, phase_limit, factor=1):
    ratio = observed / reference
    amplitude = abs(ratio) - 1
    phase = np.angle(ratio)
    passed = (abs(amplitude) <= amplitude_limit * factor) & (abs(phase) <= phase_limit * factor)
    return amplitude, phase, passed


def controls():
    totals = np.zeros((4, 2), int)
    for high in (False, True):
        elastic, signal = analytical(high, "elastic")
        for group in ("coupled", "shear", "bulk"):
            values, _ = analytical(high, group)
            indices, exact, amplitude, phase, counts = limits(high, group, values, elastic)
            totals += counts
            spectrum = abs(transform(FREQUENCIES, len(signal)) @ signal)
            assert np.all(spectrum[indices] >= 0.05 * spectrum.max())
            assert compare(exact, exact, amplitude, phase)[2].all()
            for solver_dt, padding in ((0.0025, 8), (0.005, 16)):
                refined = analytical(high, group, solver_dt, padding)[0]
                baseline = analytical(high, "elastic", solver_dt, padding)[0]
                for first, second in ((values, refined), (elastic, baseline)):
                    assert direct(high, first, second, 0.002)[:, 2].all()
                assert compare(exact, transfer(refined, baseline, indices), amplitude, phase, 0.2)[
                    2
                ].all()
            smoothed = gaussian_filter1d(values, 1.7, axis=0, mode="constant", truncate=8)
            metrics = direct(high, smoothed, values)
            ratios = compare(exact, transfer(smoothed, elastic, indices), amplitude, phase)
            print(
                high,
                group,
                "smooth L2",
                metrics[:, 0].max(),
                "band range",
                metrics[:, 1].min(),
                metrics[:, 1].max(),
                "transfers passed",
                ratios[2].sum(),
            )
            if high:
                assert np.all(metrics[:, 1] > 0.02)
    print("detectable controls", totals)
    assert np.all(totals > 0)


def evaluate(root, high, groups=GROUPS, single=False):
    passed = True

    def read(group, expanded, fp32=False):
        suffix = "-fp32" if fp32 else "-expanded" if expanded else "-original"
        data = load_station_output(root / (group + suffix))
        np.testing.assert_allclose(
            data["time_s"], np.arange(550 if high else 600) * 0.01, atol=1e-9
        )
        np.testing.assert_allclose(data["coords"] - data["coords"][0], OFFSETS - OFFSETS[0])
        return data["displacement"]

    for group in groups:
        values = analytical(high, group)[0]
        original = read(group, False, single)
        expanded = read(group, not single)
        print(group, "station, component, L2, band, scale, correlation, pass")
        passed &= direct(high, original, values, verbose=True)[:, 2].all()
        boundary = direct(high, original, expanded, 0.002)
        if single:
            print("FP32 vs FP64 L2, band", boundary[:, :2])
        else:
            print("boundary L2, band", boundary[:, :2].max(axis=0))
            passed &= boundary[:, 2].all()
        if group == "elastic":
            continue
        indices, exact, amplitude, phase, _ = limits(
            high, group, values, analytical(high, "elastic")[0]
        )
        measured = transfer(original, read("elastic", False, single), indices)
        distant = transfer(expanded, read("elastic", not single), indices)
        for label, target, factor in (("analytic", exact, 1), ("boundary", distant, 0.2)):
            relative, angle, accepted = compare(target, measured, amplitude, phase, factor)
            if label == "boundary" and single:
                print("FP32 vs FP64 amplitude and phase", relative, angle)
                continue
            print(label, "relative amplitude, phase, pass", relative, angle, accepted)
            passed &= accepted.all()
    return passed


if __name__ == "__main__":
    if len(sys.argv) == 1:
        controls()
    else:
        raise SystemExit(0 if evaluate(Path(sys.argv[1]), sys.argv[2] == "high") else 1)
