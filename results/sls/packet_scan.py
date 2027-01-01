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
        yield packet, "base", dict(solver_dt=0.001)
        if packet.offset > 0:
            yield packet, "fine", dict(spacing=250.0, solver_dt=0.001)
            yield packet, "coarse", dict(solver_dt=0.002)
            yield packet, "half", dict(solver_dt=0.0005)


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
        if not (Path(previous) / "fixed-wall-v1").is_file():
            raise ValueError("Incompatible C-PML wall condition")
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


def stability_metrics(record, control):
    """Normalize each station by the full incident vector peak."""
    peak = np.linalg.norm(control[:, :, :3], axis=2).max(axis=0)
    if not np.all(peak > 0):
        raise FloatingPointError("Missing incident pulse")
    tail = np.linalg.norm(record[-1200:, :, :3], axis=2) / peak
    early, late = np.split(tail, 2)
    first = np.sqrt(np.mean(early**2, axis=0))
    last = np.sqrt(np.mean(late**2, axis=0))
    maximum = tail.max(axis=0)
    return np.column_stack(
        (maximum, first, last, (maximum < 0.02) & (last <= 1.05 * first + 1e-5))
    )


def reflections(archive):
    (archive / "fixed-wall-v1").touch()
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
    with (
        (archive / "reflections.csv").open("w") as stream,
        (archive / "stability.csv").open("w") as stability,
    ):
        print("packet,run,offset_m,peak,early_rms,late_rms,passed", file=stability)
        print(
            "packet,run,offset_m,relative_l2,peak_ratio,same_amplitude,same_phase,local_conversion,peak_s",
            file=stream,
        )
        cases = sorted(
            absorption_cases(),
            key=lambda item: not (item[0].angle == 55 and item[0].frequency == 1),
        )
        for case, label, options in cases:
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
            if control is None:
                continue
            stable = True
            for name, recorded in [(label, measured), (label + "-expanded", control)]:
                if recorded is None or name == "thick-expanded":
                    continue
                try:
                    metrics = stability_metrics(recorded, control)
                except FloatingPointError as error:
                    failures.append((case.label, name, str(error)))
                    stable = False
                    continue
                for position, values in zip(case.positions, metrics):
                    print(case.label, name, position, *values, sep=",", file=stability, flush=True)
                    if not values[-1]:
                        failures.append((case.label, name, position, values.tolist()))
                        stable = False
            if measured is None or not stable:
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
        if label == "coarse":
            coarse = records
        if label == "half":
            for group in (slice(0, 3), slice(3, 6)):
                change = np.linalg.norm(
                    (records - original)[:, :, group], axis=(0, 2)
                ) / np.linalg.norm(records[:, :, group], axis=(0, 2))
                coarse_difference = np.linalg.norm((coarse - original)[:, :, group], axis=(0, 2))
                coarse_change = coarse_difference / np.linalg.norm(
                    original[:, :, group], axis=(0, 2)
                )
                order = np.log2(
                    coarse_difference
                    / np.linalg.norm((original - records)[:, :, group], axis=(0, 2))
                )
                print(
                    case.label,
                    group,
                    "2 to 1 ms",
                    coarse_change,
                    "within 0.5%",
                    coarse_change <= 0.005,
                    "order",
                    order,
                )
                print(case.label, "1 to 0.5 ms step variation", change)
                passed &= change.max() <= 0.005
    assert passed
