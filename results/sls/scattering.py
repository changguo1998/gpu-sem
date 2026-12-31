"""Complex partial waves and independent loss-increment checks."""

import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

from examples._shared.sem_output import load_station_output
from results.elastic.geometry import receivers
from results.elastic.packet import solve
from results.elastic.scattering import BACKGROUND, INCLUSION, canyon_field, sphere_field
from results.elastic.verify_geometry import channels, groups, incident, motion, score

from .geometry import BALL, CANYON, material, run, spectrum, speeds


def reference(kind, mode, degree=40, period=64, cutoff=5, control=False, elastic=False):
    frequency, weights = spectrum(period, cutoff)
    if kind == "sphere":
        primary, shear = speeds(BALL, frequency)
        medium = (primary / 1000, shear / 1000, 2.2)
        field = sphere_field(
            frequency, mode, degree, BACKGROUND if control else INCLUSION if elastic else medium
        )
    else:
        shear = speeds(CANYON, frequency)[1]
        field = canyon_field(frequency, mode, -1 if control else degree, shear[:, None] / 1000)
    values = field.conj() * (weights * period * 250).reshape((-1,) + (1,) * (field.ndim - 1))
    return np.fft.irfft(
        np.concatenate([np.zeros_like(values[:1]), values]), n=period * 500, axis=0
    )[1 : 2751 if kind == "sphere" else 2501]


def relative(actual, target):
    return np.linalg.norm(actual - target) / np.linalg.norm(target)


def band(values):
    coefficients = np.fft.rfft(values, axis=0)
    coefficients[np.fft.rfftfreq(len(values), 0.002) > 3] = 0
    return np.fft.irfft(coefficients, axis=0)


def check_reference():
    for kind, modes in (("sphere", ("P", "S")), ("canyon", (0, 30))):
        for mode in modes:
            exact = reference(kind, mode)
            flat = reference(kind, mode, control=True)
            baseline = reference(kind, mode, elastic=True) if kind == "sphere" else flat
            if kind == "sphere":
                assert relative(flat, incident(kind, mode)) < 1e-5
            for params in [(32, 64, 5), (40, 32, 5), (40, 64, 4)]:
                difference = reference(kind, mode, *params) - exact
                errors = [
                    np.linalg.norm(change) / np.linalg.norm(signal)
                    for change, signal in zip(
                        groups(kind, difference), groups(kind, exact - baseline), strict=True
                    )
                ]
                print(kind, mode, params, errors)
                assert max(errors) < 0.002


def read(record, kind, mode="S"):
    np.testing.assert_allclose(record["coords"], receivers(kind), atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        record["time_s"], np.arange(1, 2751 if kind == "sphere" else 2501) * 0.002, atol=1e-7
    )
    return channels(kind, mode, record)


def archive(root, mode, index, count, control):
    name = "control" if control else "actual"
    path = Path(f"{mode}-{index}") / name
    if "SEM_SLS_SPHERE_ELASTIC_DIR" in os.environ:
        record = load_station_output(Path(os.environ["SEM_SLS_SPHERE_ELASTIC_DIR"]) / path)
    else:
        record = solve(root / "elastic" / path, "sphere", count, mode, control, index == 3)
    np.testing.assert_array_equal(record["steps"], np.arange(1, 2751) * (10 if index == 3 else 5))
    return record


def verify(root, kind):
    sphere = kind == "sphere"
    if sphere:
        baseline = archive(root, "S", 2, 16, False)
        null = solve(root / "lossless", kind, 16, "S", material=partial(material, lossless=True))
        expected = read(baseline, kind)
        actual = read(null, kind)
        assert score(actual[:, :, :3], expected[:, :, :3], 0.001)
        flat = read(archive(root, "S", 2, 16, True), kind)
        for observed, target in zip(
            groups(kind, actual - flat), groups(kind, expected - flat), strict=True
        ):
            assert relative(observed, target) <= 0.002
    for mode in ("P", "S") if sphere else (0, 30):
        target = reference(kind, mode)
        flat = incident(kind, mode) if sphere else reference(kind, mode, control=True)
        exact = groups(kind, target - flat)
        if sphere:
            increments = groups(kind, target - reference(kind, mode, elastic=True))
        errors = []
        for index, count in enumerate((8, 12, 16, 16) if sphere else (6, 12, 24, 24)):
            directory = root / f"{mode}-{index}"
            control = (
                archive(root, mode, index, count, True)
                if sphere
                else run(directory / "control", kind, count, mode, True, index == 3)
            )
            total = run(directory / "actual", kind, count, mode, False, index == 3)
            if sphere:
                elastic = archive(root, mode, index, count, False)
                for key in ("strain_station_index", "coords", "time_s"):
                    for other in (control, elastic):
                        np.testing.assert_array_equal(total[key], other[key])
            actual, base = [read(record, kind, mode) for record in (total, control)]
            assert score(motion(kind, base), motion(kind, flat), 0.005)
            scattered = groups(kind, actual - base)
            errors.append(
                [relative(value, ideal) for value, ideal in zip(scattered, exact, strict=True)]
            )
            print(mode, index, errors[-1], flush=True)
            if index < 2:
                continue
            assert score(motion(kind, actual), motion(kind, target), 0.02, True)
            for value, ideal in zip(scattered, exact, strict=True):
                assert score(value, ideal, 0.05)
            if sphere:
                for value, ideal in zip(
                    groups(kind, actual - read(elastic, kind)), increments, strict=True
                ):
                    print("loss increment", relative(value, ideal))
                    assert relative(value, ideal) <= 0.10
            if index == 2:
                previous, prior = actual, scattered
            else:
                assert score(motion(kind, actual), motion(kind, previous), 0.002)
                for channel, (value, original) in enumerate(zip(scattered, prior, strict=True)):
                    if mode == "S" and channel == 1:
                        print("SP broadband diagnostic", score(value, original, 0.005))
                        value, original = band(value), band(original)
                    assert score(value, original, 0.005)
        assert np.all(np.diff(errors[:3], axis=0) < 0)


if __name__ == "__main__":
    if sys.argv[1] == "reference":
        check_reference()
    else:
        verify(Path(sys.argv[2]), sys.argv[1])
