"""P4 three- and five-layer surface waveforms and loss increments."""

from pathlib import Path

import numpy as np

from .convergence import SLS_DIR, SURFACE_MODELS, _require_reference_python
from .material_band import mechanism, source_band
from .station_cases import execute

NAMES = ("three_layer", "five_layer")
FREQUENCY_HZ = 2.25
TIMES = np.arange(600) * 0.005
OFFSETS = np.array([[distance, 0, -750] for distance in (1000, 2000, 3000)])
FREQUENCIES = np.arange(0.5, 5.01, 0.25)
BANDS = ((0.5, 2), (2, 3), (3, 4), (4, 5))


def layers(name, lossless):
    values = np.array(SURFACE_MODELS[name])
    if lossless:
        values[:, 4:] = 1e9
    return values


def relaxation(materials):
    return np.array(
        [
            [*mechanism(shear, FREQUENCY_HZ), mechanism(bulk, FREQUENCY_HZ)[1]]
            for shear, bulk in materials[:, 4:]
        ]
    )


def pulse(time_s):
    phase = np.pi * (FREQUENCY_HZ * time_s - 1.2)
    return 1e18 * (1 - 2 * phase**2) * np.exp(-(phase**2))


def axes(subdivisions):
    # All grids contain the source and receivers at the same horizontal vertices.
    def horizontal(start, end, count):
        widths = np.r_[np.linspace(250, 750, count), np.full(4, 750)]
        core = np.linspace(start, end, round((end - start) * subdivisions / 1000) + 1)
        edges = np.cumsum(widths)
        return np.r_[start - edges[::-1], core, end + edges]

    depths = np.r_[
        np.linspace(0, 500, 4),
        np.arange(725, 1851, 225),
        np.linspace(1850, 8500, 15)[1:],
        8500 + np.arange(1, 5) * 475,
    ]
    return horizontal(-1000, 4000, 11), horizontal(-1000, 1000, 14), depths


def errors(observed, reference):
    """One relative error per station and nonzero component."""
    denominator = np.linalg.norm(reference, axis=0)
    assert np.all(denominator > 0)
    return np.linalg.norm(observed - reference, axis=0) / denominator


def metrics(values, reference):
    yield "full", errors(values, reference)
    for lower, upper in BANDS:
        # Quadrature over finite-window spectra, not independent Fourier bins.
        frequencies = np.linspace(lower, upper, 101)
        transform = np.exp(-2j * np.pi * frequencies[:, None] * TIMES)
        transform[[0, -1]] /= np.sqrt(2)

        def spectrum(record):
            return (transform @ record.reshape(len(TIMES), -1)).reshape(101, 3, 2)

        yield f"{lower}-{upper}", errors(spectrum(values), spectrum(reference))


def references(directory: Path, name):
    directory.mkdir(parents=True, exist_ok=True)
    lower, upper = source_band(FREQUENCY_HZ, 0.001, 3)
    assert lower < FREQUENCIES.min() and upper > FREQUENCIES.max()
    responses = []
    for lossless in (False, True):
        label = name + ("-elastic" if lossless else "-loss")
        materials = layers(name, lossless)
        np.savez(
            directory / f"{label}.npz",
            source=[0.0, 0.0, 750.0],
            offsets=OFFSETS,
            time_s=TIMES,
            stf_t=TIMES,
            stf_values=pulse(TIMES),
            reference_hz=FREQUENCY_HZ,
            tau_times=relaxation(materials),
        )
        np.savez(directory / f"{label}-layers.npz", layers=materials)
        execute(
            directory,
            _require_reference_python(),
            SLS_DIR / "surface_reference.py",
            directory,
            label,
        )
        with np.load(directory / f"{label}-reference.npz") as reference:
            responses.append(
                np.stack([reference[key][:, :, [0, 2]] for key in ("base", "fine", "long")])
            )
    # Resolve the smaller loss increment, too.
    for label, response in zip(
        ("loss", "elastic", "difference"), [*responses, responses[0] - responses[1]]
    ):
        for control, coarse, fine in zip(("dk", "length"), response[:-1], response[1:]):
            changes = {band: float(change.max()) for band, change in metrics(coarse, fine)}
            print(name, label, control, changes, flush=True)
            assert max(changes.values()) <= 0.002
    return tuple(response[-1] for response in responses)


def assess(values, reference, label):
    actual = values[:, :, [0, 2]]
    changes = dict(metrics(actual, reference))
    corr = np.array(
        [
            [np.corrcoef(actual[:, i, j], reference[:, i, j])[0, 1] for j in range(2)]
            for i in range(3)
        ]
    )
    leakage = np.linalg.norm(values[:, :, 1], axis=0) / np.linalg.norm(reference, axis=(0, 2))
    for band, ratios in changes.items():
        print(label, band, "relative L2 radial vertical", ratios.tolist())
    print(label, "correlation", corr.tolist(), "leakage", leakage)
    return bool(
        all(np.all(change <= 0.02) for change in changes.values())
        and np.all(corr >= 0.999)
        and np.all(leakage <= 0.001)
    )


def diagnostics(directory, label, values, reference):
    transform = np.exp(-2j * np.pi * FREQUENCIES[:, None] * TIMES)
    with (directory / f"{label}-spectrum.csv").open("w") as stream:
        print("distance_km,component,hz,reference_magnitude,amplitude_bias,phase_rad", file=stream)
        for i in range(3):
            for j, component in enumerate(("radial", "vertical")):
                target = transform @ reference[:, i, j]
                ratio = (transform @ values[:, i, j]) / target
                for frequency, magnitude, delta in zip(FREQUENCIES, abs(target), ratio):
                    print(
                        i + 1,
                        component,
                        frequency,
                        magnitude,
                        abs(delta) - 1,
                        np.angle(delta),
                        sep=",",
                        file=stream,
                    )


def check_differences(lossy, half_step, elastic, reference, lossless_reference):
    step = errors(half_step, lossy)
    increment = errors(lossy - elastic, reference - lossless_reference)
    print("half step", step.tolist(), "loss increment", increment.tolist())
    return bool(np.all(step <= 0.005) and np.all(increment <= 0.10))
