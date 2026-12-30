"""Check causal SLS fits, usable source bands and waveform discrimination."""

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq

from examples._shared.sls_reference import green, modulus, seiscl, waveform
from preprocess.attenuation import compute_tau_from_q

GRID = np.unique(np.r_[np.geomspace(0.005, 12, 10001), 0.05, 1, 2, 3, 4, 6])
BAND = (GRID >= 0.05) & (GRID <= 3)


def mechanism(quality, anchor):
    return tuple(
        values.ravel()
        for values in compute_tau_from_q(np.full((1, 1, 1, 1), quality, dtype=float), 1, f0=anchor)
    )


def quality_factor(values):
    return values.real / values.imag


def intervals(error):
    delta = error(GRID) - 0.03
    roots = [
        brentq(lambda value: error(value) - 0.03, GRID[index], GRID[index + 1])
        for index in np.flatnonzero(np.diff(delta <= 0))
    ]
    edges = [GRID[0], *roots, GRID[-1]]
    return [(low, high) for low, high in zip(edges, edges[1:]) if error((low + high) / 2) <= 0.03]


def source_band(main, solver_dt, duration):
    samples = np.arange(round(duration / solver_dt)) * solver_dt
    phase = np.pi * (main * samples - 1.2)
    signal = (1 - 2 * phase**2) * np.exp(-(phase**2))

    def level(frequency_hz):
        return (
            abs(signal @ np.exp(-2j * np.pi * frequency_hz * samples))
            / abs(signal @ np.exp(-2j * np.pi * main * samples))
            - 0.05
        )

    return brentq(level, 0, main), brentq(level, main, 4 * main)


def scan(anchor):
    for quality in (5, 10, 20, 25, 35, 40, 80, 100, 200, 1000, np.inf):
        stress, strain = mechanism(quality, anchor)
        if np.isinf(quality):
            np.testing.assert_array_equal(stress, strain)
            continue

        def error(ratio):
            return abs(
                quality_factor(modulus(ratio * anchor, stress, strain, 1, anchor)) / quality - 1
            )

        values = error(GRID)
        print(
            anchor,
            quality,
            "max in/out",
            max(values[BAND]),
            max(values[~BAND]),
            "eligible",
            intervals(error),
        )
        if quality >= 10 and not max(values[BAND]) <= 0.03:
            raise ValueError("In-band Q error")


def longitudinal(shear, bulk):
    def errors(ratio):
        sls = []
        causal = []
        deviations = []
        for quality, reference in ((shear, 32.4), (bulk, 35.1)):
            times = mechanism(quality, 1)
            fitted = modulus(ratio, *times, reference)
            sls.append(fitted)
            causal.append(
                reference * ratio ** (2 * np.arctan(1 / quality) / np.pi) * (1 + 1j / quality)
            )
            if np.isfinite(quality):
                deviations.append(abs(quality_factor(fitted) / quality - 1))
        target = quality_factor(sum(causal))
        mismatch = abs(quality_factor(sum(sls)) / target - 1)
        drift = target * (32.4 / shear + 35.1 / bulk) / 67.5 - 1
        return np.maximum.reduce([*deviations, mismatch]), mismatch, drift

    eligible = intervals(lambda ratio: errors(ratio)[0])
    print("Q pair", shear, bulk, "joint bands", eligible)
    for main, solver_dt, duration in ((1, 0.005, 6), (1.5, 0.005, 5.5)):
        low, high = source_band(main, solver_dt, duration)
        ratios = np.geomspace(low, high, 10001)
        _, mismatch, drift = errors(ratios)
        print(
            "source",
            main,
            low,
            high,
            "P fit",
            max(mismatch),
            "P drift",
            min(drift),
            max(drift),
            "ref/source",
            [
                (high / end / main, low / start / main)
                for start, end in eligible
                if high / end <= low / start
            ],
        )


def check_reference():
    signal = np.array([1.0, -1.0])[:, None] * [1, 3, 0]
    biased = signal * [1.05, 1, 1]
    assert waveform(biased, signal)[-1] and not waveform(biased[:, 0], signal[:, 0])[-1]
    offsets = np.array([[3000.0, 0, 0], [5000, 0, 0], [6000, 0, 0], [10000, 0, 0]])
    force = np.array([0.8, 0.6, 0])
    stress, shear = mechanism(25, 1)
    bulk = mechanism(35, 1)[1]
    samples = np.arange(550) * 0.01

    def pulse(time):
        phase = np.pi * (time - 1.2)
        return (1 - 2 * phase**2) * np.exp(-(phase**2))

    # Independent retarded-time Stokes integral.
    elastic = green((stress, stress, stress), 0.01, pulse(samples), offsets, force)
    for index, (radius, _, _) in enumerate(offsets):
        near = (
            quad_vec(
                lambda delay: delay * pulse(samples - delay),
                radius / 5000,
                radius / 3000,
                epsabs=1e-12,
            )[0]
            / radius**3
        )
        target = (
            np.column_stack(
                (
                    pulse(samples - radius / 5000) / radius / 5000**2 + 2 * near,
                    pulse(samples - radius / 3000) / radius / 3000**2 - near,
                    np.zeros_like(samples),
                )
            )
            * force
            / (4 * np.pi * 2700)
        )
        compare("Stokes", elastic[:, index], target)
    args = (stress, shear, bulk), 0.01, pulse(samples), offsets, force
    reference = green(*args)
    compare("SeisCL", reference, seiscl(*args))
    compare("padding", reference, green(*args, padding=16))
    compare(
        "sampling",
        reference,
        green(args[0], 0.005, pulse(np.arange(1100) * 0.005), offsets, force)[::2],
    )


def compare(name, observed, target):
    relative = (
        np.linalg.norm(observed - target, axis=0)
        if target.ndim == 2
        else np.linalg.norm((observed - target).reshape(len(target), -1), axis=0)
    )
    norms = np.linalg.norm(target.reshape(len(target), -1), axis=0)
    peak = max(relative[norms > 0] / norms[norms > 0])
    print(name, peak)
    if not peak <= 0.002:
        raise ValueError(name)


if __name__ == "__main__":
    for anchor in (0.5, 1, 2, 5, 10, 20):
        scan(anchor)
    for pair in ((25, 35), (25, np.inf), (np.inf, 35)):
        longitudinal(*pair)
    check_reference()
