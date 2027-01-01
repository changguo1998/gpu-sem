"""P4 C-PML and critical-incidence measurement matrices."""

import os
import shutil
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from examples._shared.sem_output import load_station_output

from .packet_grid import geometry, simulate, traces
from .packet_reference import (
    BACKGROUND,
    Packet,
    coefficient_errors,
    eigenfield,
    modes,
    projection,
    reference,
    transitions,
)
from .stability import relative


def absorption_cases():
    for mode, angle, frequency in product(("P", "SV", "SH"), (0, 30, 55), (1, 2)):
        packet = Packet(mode, angle, frequency)
        yield packet, "base", {}
        if frequency == 2 and angle != 30:
            for shear, bulk in ((np.inf, np.inf), (200, 300)):
                medium = replace(BACKGROUND, q_mu=shear, q_kappa=bulk)
                yield replace(packet, left=medium), "base", {}
            yield packet, "thick", dict(thickness=7500.0)
            if angle == 55:
                yield packet, "fine", dict(spacing=250.0)
                yield packet, "half", dict(solver_dt=0.001)


def critical_cases():
    for packet in transitions():
        yield packet, "base", {}
        if packet.offset > 0:
            yield packet, "fine", dict(spacing=250.0)
            yield packet, "half", dict(solver_dt=0.001)


def jobs(critical):
    for case, label, options in critical_cases() if critical else absorption_cases():
        yield case, label, options
        if not critical and label != "thick":
            yield case, label + "-expanded", dict(options, expanded=True)


def channel(case, record):
    """Separate the local reflected displacement amplitudes at a physical gauge."""
    waves, _, _ = modes(case, np.array([case.frequency]))
    phase = np.exp(2j * np.pi * case.frequency * case.samples)
    spectra = phase @ record
    if case.mode == "SH":
        return {"sh": spectra[2]}
    # P and SV have orthogonal divergence/curl signatures, including evanescence.
    return {
        name: spectra[index] / waves["r_" + name][1][0, index]
        for name, index in (("p", 6), ("s", 7))
    }


def reflection_metrics(case, measured, control):
    difference = measured - control
    frequency = np.array([case.frequency])
    normal, incident, _ = eigenfield(case.left, frequency, case.tangent, case.mode, 1)
    active = {"P": "p", "SV": "s", "SH": "sh"}[case.mode]
    index = {"P": 6, "SV": 7, "SH": 2}[case.mode]
    rows = []
    for i, position in enumerate(case.positions):
        direct = control[:, i, :3]
        residual = difference[:, i, :3]
        ratio = relative(measured[:, i, :3], direct)
        residual_norm = np.linalg.norm(residual, axis=1)
        peak = residual_norm.max() / np.linalg.norm(direct, axis=1).max()
        amplitude = np.exp(2j * np.pi * case.frequency * case.samples) @ control[:, i, index]
        amplitude /= incident[0, index]
        # Only the same mode is continued to the entrance. Converted amplitudes
        # stay local to avoid exponential amplification of evanescent noise.
        converted = channel(case, difference[:, i])
        same = converted.pop(active) / amplitude * np.exp(2j * position * normal[0])
        conversion = abs(next(iter(converted.values())) / amplitude) if converted else 0.0
        rows.append(
            (
                ratio,
                peak,
                abs(same),
                np.angle(same),
                conversion,
                case.samples[residual_norm.argmax()],
            )
        )
    return np.array(rows)


def normal_impedance(case):
    shear, lame, _ = case.left.complex_moduli(2 * np.pi * case.frequency)
    unrelaxed_shear, unrelaxed_lame, _ = case.left.sls_parameters()[-3:]
    material = lame + 2 * shear if case.mode == "P" else shear
    layer = unrelaxed_lame + 2 * unrelaxed_shear if case.mode == "P" else unrelaxed_shear
    # The P and SV backward polarization vectors change sign at normal incidence.
    orientation = 1 if case.mode == "SH" else -1
    return (
        orientation * (np.sqrt(material) - np.sqrt(layer)) / (np.sqrt(material) + np.sqrt(layer))
    )


def packet_record(case, destination, **options):
    previous = os.environ.get("SEM_SLS_PACKET_DIR")
    if previous:
        source = Path(previous) / case.label / destination.name / "stations.h5"
        if source.is_file():
            if not (Path(previous) / "causal-memory").is_file() and not (
                np.isinf(case.left.q_mu) and np.isinf(case.left.q_kappa)
            ):
                raise ValueError(f"Invalid initial memory in {source}")
            _, sizes, origin = geometry(
                case,
                options.get("spacing", 500.0),
                options.get("expanded", False),
                options.get("thickness", 2500.0),
            )
            output = load_station_output(source)
            np.testing.assert_allclose(output["time_s"], case.samples, rtol=1e-6)
            np.testing.assert_allclose(output["coords"][:, 0] - origin, case.positions)
            np.testing.assert_allclose(output["coords"][:, 1:], np.tile(sizes[1:] / 2, (3, 1)))
            np.testing.assert_array_equal(
                output["steps"], np.rint(case.samples / options.get("solver_dt", 0.002))
            )
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, destination)
            print("Reusing", source)
            return traces(output, case)
    return simulate(case, destination, **options)


def reflections(archive):
    controls = {}
    failures = []
    (archive / "causal-memory").write_text("exp(-i omega t), denominator 1 - i omega tau\n")

    def record(packet, destination, **parameters):
        try:
            return packet_record(packet, destination, **parameters)
        except FloatingPointError as error:
            failures.append((packet.label, destination.name, str(error)))
            print("Invalid record", failures[-1])
            return None

    # Finish independent pairs even when another packet has diverged.
    with (archive / "reflections.csv").open("w") as stream:
        print(
            "packet,run,offset_m,relative_l2,peak_ratio,same_amplitude,same_phase,local_conversion,peak_s",
            file=stream,
        )
        for case, label, options in absorption_cases():
            directory = archive / case.label
            measured = record(case, directory / label, **options)
            if label != "thick":
                control = record(case, directory / (label + "-expanded"), expanded=True, **options)
                if (
                    label == "base"
                    and case.left == BACKGROUND
                    and case.frequency == 2
                    and case.angle != 30
                ):
                    controls[case] = control
            else:
                control = controls.pop(case)
            if measured is None or control is None:
                continue
            ratios = reflection_metrics(case, measured, control)
            assert np.isfinite(ratios).all()
            print(case.label, label, ratios.tolist())
            for position, row in zip(case.positions, ratios):
                print(case.label, label, position, *row, sep=",", file=stream, flush=True)
            if not case.angle:
                predicted = normal_impedance(case)
                print(
                    "normal incidence, predicted complex coefficient",
                    predicted,
                    "observed minus predicted",
                    ratios[:, 2] * np.exp(1j * ratios[:, 3]) - predicted,
                )
    assert not failures, failures
    print("Completed reflection diagnostics. The distance scan determines station suitability.")


def check_interface(case, observed, expected):
    errors = []
    for group in (slice(0, 3), slice(3, 6)):
        ratios = np.linalg.norm((observed - expected)[:, :, group], axis=(0, 2)) / np.linalg.norm(
            expected[:, :, group], axis=(0, 2)
        )
        errors.extend(ratios)
    errors.append(relative(observed[:, 0, 3:6], observed[:, 1, 3:6]))
    measured, decay = projection(case, observed)
    print(case.label, "waveforms and traction mismatch", errors, "decay error", decay)
    passed = bool(max(errors) <= 0.02 and decay <= 0.05)
    for key, value in measured.items():
        target = case.exact[key]
        ratios = coefficient_errors(value, target)
        print(key, "measured", value, "theory", target, "fractions of tolerance", ratios)
        passed &= max(ratios) <= 1
    return passed


def critical(archive):
    passed = True
    for case, label, options in critical_cases():
        records = simulate(case, archive / case.label / label, **options)
        if label == "base":
            exact = reference(case, 1921)
            original = records
        passed &= check_interface(case, records, exact)
        if label == "half":
            for group in (slice(0, 3), slice(3, 6)):
                change = np.linalg.norm(
                    (records - original)[:, :, group], axis=(0, 2)
                ) / np.linalg.norm(records[:, :, group], axis=(0, 2))
                print(case.label, "step variation", change)
                passed &= change.max() <= 0.005
    assert passed
