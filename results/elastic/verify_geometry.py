"""Acceptance of unfitted station traces on three elastic benchmarks."""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np

from .geometry import receivers, tilted
from .packet import pulse, solve
from .scattering import reference


def score(candidate, target, limit, correlate=False):
    def traces(values):
        return values.swapaxes(0, 1).reshape(values.shape[1], -1)

    observed, expected = map(traces, (candidate, target))
    strength = np.linalg.norm(expected, axis=1)
    assert strength.max() > 0
    errors = np.linalg.norm(observed - expected, axis=1) / np.maximum(
        strength, 0.05 * strength.max()
    )
    print("limit", limit, "relative", errors, flush=True)
    if correlate:
        for actual, ideal in zip(observed, expected, strict=True):
            assert np.corrcoef(actual, ideal)[0, 1] >= 0.999
    return errors.max() <= limit


def lamb(root):
    analytical = import_module("examples.verification.surface-lamb.run")
    assert analytical.earliest_boundary_reflection_s() > 2
    times = np.arange(1001) * 0.002
    coarse, fine = [
        analytical.compute_analytical_reciprocity_tensor(
            times, n_quad_pts=48, n_seg=800, time_refinement=level
        )
        for level in (4, 8)
    ]
    for mode, direction in [("normal", analytical.E_VERTICAL), ("radial", analytical.E_RADIAL)]:
        target = analytical.project_rtz(fine @ direction)
        assert np.linalg.norm((fine - coarse) @ direction) <= 0.002 * np.linalg.norm(target)
        for angle in (0, 15, 30):
            _, rotation = tilted(angle)
            record = solve(root / f"{mode}-{angle}", "tilted", angle, mode)
            np.testing.assert_allclose(record["time_s"], times, atol=2e-7)
            local = record["displacement"] @ rotation
            if angle == 0:
                baseline = local
            assert score(local, baseline, 0.001)
            projected = analytical.project_rtz(local[:, 0])
            assert score(projected[:, [0, 2]], target[:, [0, 2]], 0.02, True)
            assert abs(projected[:, 1]).max() <= 0.001 * abs(target).max()
            stress = record["stress"][:, record["strain_station_index"] > 0]
            tensor = stress[..., [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(*stress.shape[:2], 3, 3)
            for station in tensor.swapaxes(0, 1):
                assert np.linalg.norm(station @ rotation[:, 2]) <= 0.02 * np.linalg.norm(station)


def incident(kind, mode):
    points = receivers(kind)
    if kind == "canyon":
        times = np.arange(1, 2501)[:, None] * 0.002
        angle = np.deg2rad(mode)
        return (
            sum(
                pulse(
                    times
                    - 2
                    - (points[:, 0] * np.sin(angle) + sign * points[:, 2] * np.cos(angle)) / 2500
                )[0]
                for sign in (-1, 1)
            )
            * 1e-6
        )
    times = np.arange(1, 2751)[:, None] * 0.002
    primary = mode == "P"
    speed = 4000 if primary else 2500
    displacement, velocity, _ = pulse(times - (points[:, 2] + 7000) / speed)
    fields = np.zeros((*times.shape[:1], len(points), 7))
    fields[:, :, 2 if primary else 0] = displacement
    fields[:, :, 3 if primary else 5] = -velocity / speed * (1 if primary else 0.5)
    return fields * 1e-6


def channels(kind, mode, record):
    displacement = record["displacement"]
    if kind == "canyon":
        assert np.max(abs(displacement[:, :, [0, 2]])) <= 0.001 * np.max(
            abs(displacement[:, :, 1])
        )
        if mode == 0:
            assert score(displacement[:, [0, 1, 5, 6]], displacement[:, [4, 3, 8, 7]], 0.001)
        return displacement[:, :, 1]
    indices = record["strain_station_index"]
    derivatives = np.concatenate([record["divergence"], record["rotation"]], axis=2)
    averaged = np.stack(
        [derivatives[:, indices == index].mean(axis=1) for index in range(len(record["coords"]))],
        axis=1,
    )
    return np.concatenate([displacement, averaged], axis=-1)


def groups(kind, values):
    if kind == "canyon":
        return [values]
    return [values[:, :18, :3], values[:, :18, 3:4], values[:, :18, 4:]]


def motion(kind, values):
    return values if kind == "canyon" else values[:, :, :3]


def scatter(root, kind):
    canyon = kind == "canyon"
    counts = (6, 12, 24) if canyon else (8, 12, 16)
    for mode in (0, 30) if canyon else ("P", "S"):
        target = reference(kind, mode)
        flat = incident(kind, mode)
        exact = groups(kind, target - flat)
        sampling = {}
        levels = (*counts, counts[-1])
        # Keep each half-step comparison within one solver precision.
        for precision in ("bin", "bin-fp64") if mode == "S" else ("bin",):
            double = precision == "bin-fp64"
            errors = []
            passed = True
            for index in range(2 if double else 0, 4):
                directory = (root / "fp64" if double else root) / f"{mode}-{index}"
                print("solver", precision, "case", directory, flush=True)
                control, total = station_pair(
                    directory, kind, mode, levels[index], index, precision, sampling
                )
                scattered = groups(kind, total - control)
                passed &= score(motion(kind, control), motion(kind, flat), 0.005)
                errors.append(
                    [
                        np.linalg.norm(actual - ideal) / np.linalg.norm(ideal)
                        for actual, ideal in zip(scattered, exact, strict=True)
                    ]
                )
                if index >= 2:
                    passed &= score(motion(kind, total), motion(kind, target), 0.02, True)
                    for actual, ideal in zip(scattered, exact, strict=True):
                        passed &= score(actual, ideal, 0.05)
                if index == 2:
                    previous = total, scattered
                if index == 3:
                    passed &= score(motion(kind, total), motion(kind, previous[0]), 0.002)
                    passed &= check_half_step(mode, double, scattered, previous[1])
            print(precision, "scattering errors", errors)
            assert passed and (double or np.all(np.diff(errors[:3], axis=0) < 0))


def station_pair(directory, kind, mode, count, index, precision, sampling):
    fields = []
    for name, control in (("control", True), ("actual", False)):
        record = solve(
            directory / name, kind, count, mode, control, index == 3, precision=precision
        )
        if mode == "S" and index >= 2:
            for key in ("coords", "time_s", "strain_station_index"):
                if precision == "bin":
                    sampling[index, name, key] = record[key]
                else:
                    np.testing.assert_array_equal(record[key], sampling[index, name, key])
        fields.append(channels(kind, mode, record))
    return fields


def check_half_step(mode, double, scattered, previous):
    passed = True
    for index, (actual, ideal) in enumerate(zip(scattered, previous, strict=True)):
        within_limit = score(actual, ideal, 0.005)
        # Group 1 is divergence. Only the S-to-P time test uses FP64 for acceptance.
        if mode == "S" and index == 1:
            label = "FP64 acceptance" if double else "FP32 diagnostic"
            print("SP half-step", label, "PASS" if within_limit else "FAIL", flush=True)
            if not double:
                assert np.isfinite(actual).all() and np.isfinite(ideal).all()
                continue
        passed &= within_limit
    return passed


if __name__ == "__main__":
    case = sys.argv[1]
    destination = Path(sys.argv[2])
    if case == "tilted":
        lamb(destination)
    else:
        scatter(destination, case)
