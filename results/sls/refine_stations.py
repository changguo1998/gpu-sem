"""Separate time, spatial and source-placement errors on fixed station lines."""

import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.special import roots_jacobi

from examples._shared.sls_reference import green, waveform
from results.sls.propagation import run, settings
from results.sls.spectrum import FORCE, FREQUENCIES, OFFSETS, analytical, projections, transform

GRIDS = ((1000.0, 4), (800.0, 4), (2000 / 3, 4), (800.0, 2), (800.0, 3), (800.0, 5))


def configuration(spacing, order, stride, shift):
    first = roots_jacobi(order - 1, 1, 1)[0][0]
    minimum = spacing * (1 + first) / 2
    safety = float(50 / ((stride - 0.5) * minimum))
    size = round(44000 / spacing)
    source = np.full(3, 20000.0) + shift
    return settings(
        [size] * 3,
        spacing,
        order,
        round(4000 / spacing),
        source,
        OFFSETS - shift,
        5.5,
        1.5,
        (25.0, 35.0),
        safety=safety,
    )


def observation(root, grid, stride, shift, backend=8, crosscheck=False):
    name = f"grid-{grid}-stride-{stride}-offset-{int(shift[0])}"
    if crosscheck:
        name += "-cuda-check"
    directory = root / name
    if not (directory / "stations.h5").exists():
        config = configuration(*GRIDS[grid], stride, shift)
        run(root, name, config, backend, 64, stride=stride)
    with h5py.File(directory / "config.h5") as handle:
        simulation = handle["simulation"].attrs
        spacing, order = GRIDS[grid]
        assert simulation["polynomial_order"] == order
        assert all(simulation[f"n{axis}_elements"] == round(44000 / spacing) for axis in "xyz")
        assert not handle["output/wavefield"].attrs["enabled"] and not simulation["restart_dt_s"]
        np.testing.assert_allclose([handle["source"].attrs[axis] for axis in "xyz"], 20000 + shift)
        solver_dt = simulation["solver_dt"]
        assert abs(solver_dt - 0.01 / stride) < 1e-12
        cells = handle["source/cells"]
        if not np.any(shift):
            assert len(cells["cell_ids"]) == 8
            np.testing.assert_allclose(cells["weights"][:].sum(), 1, atol=1e-12)
    with h5py.File(directory / "stations.h5") as stations:
        assert stations["displacement"].dtype == np.float64
        np.testing.assert_allclose(stations["time_s"][:], np.arange(550) * 0.01, atol=1e-9)
        np.testing.assert_allclose(stations["coords"][:], OFFSETS + 20000)
        return stations["displacement"][:]


def summarize(values, target):
    # Preserve signs on the phase residual for the near and far traces.
    matrix = transform(FREQUENCIES, len(values))
    errors = []
    for index, (observed, reference) in enumerate(zip(projections(values), projections(target))):
        errors.append([waveform(first, second)[0] for first, second in zip(observed, reference)])
        if index % 4 in (1, 3):
            component = 1
        else:
            component = 2
        print(
            "station phase",
            index,
            np.angle((matrix @ observed[component]) / (matrix @ reference[component])),
        )
    print("relative errors", np.array(errors))
    return np.array(errors)


def differences(values):
    return np.array(
        [[np.linalg.norm(component) for component in row] for row in projections(values)]
    )


def refine(root, grid):
    reference = analytical(True, "coupled", 0.0025, 16)[0]
    records = []
    backend = 8
    for stride in (2, 4, 8, 16):
        record = observation(root, grid, stride, np.zeros(3), backend)
        # These grids fit in 16 GiB with the dense SLS and C-PML arrays.
        if stride == 2 and grid in (0, 3, 4):
            device = observation(root, grid, stride, np.zeros(3), "cuda", True)
            discrepancy = np.linalg.norm(device - record) / np.linalg.norm(record)
            print("CUDA vs MPI", grid, discrepancy, flush=True)
            if not discrepancy <= 1e-12:
                raise ValueError("FP64 backend mismatch")
            backend = "cuda"
        print("raw", grid, stride)
        summarize(record, reference)
        records.append(record)
    while True:
        changes = [differences(second - first) for first, second in zip(records[:-1], records[1:])]
        rates = np.log2(np.array(changes[:-1]) / changes[1:])
        coarse = (4 * records[-2] - records[-3]) / 3
        extrapolated = (4 * records[-1] - records[-2]) / 3
        residual = differences(coarse - extrapolated) / differences(extrapolated - reference)
        print("time changes", changes, "orders", rates, "remaining fraction", residual, flush=True)
        if np.all(residual <= 0.1):
            if not np.all((rates[-1] >= 1.8) & (rates[-1] <= 2.2)):
                raise ValueError("Unresolved temporal order")
            # Compare near-to-far propagation before and after time extrapolation.
            from results.sls.spectrum import transfer

            indices = np.arange(len(FREQUENCIES))
            spatial = transfer(extrapolated, reference, indices)
            temporal = transfer(records[0], extrapolated, indices)
            print("space phase", np.angle(spatial), "time phase", np.angle(temporal))
            print("space amplitude", abs(spatial) - 1, "time amplitude", abs(temporal) - 1)
            return summarize(extrapolated, reference)
        stride *= 2
        records.append(observation(root, grid, stride, np.zeros(3), backend))


def source_check(root):
    for shift in (np.full(3, 400.0), np.array([560.0, 400.0, 400.0])):
        records = observation(root, 1, 16, shift)
        with h5py.File(root / f"grid-1-stride-16-offset-{int(shift[0])}" / "config.h5") as config:
            signal = config["source/stf_values"][:]
        times = np.load(root / "grid-1-stride-16-offset-400" / "times.npy")
        reference = green(times, 0.01 / 16, signal, OFFSETS - shift, FORCE)[::16]
        for index in range(len(OFFSETS)):
            first, second = records[:, index], reference[:, index]
            peak = np.argmax(np.linalg.norm(first, axis=1)) - np.argmax(
                np.linalg.norm(second, axis=1)
            )
            print(
                "shift, station, scale, peak lag (s)",
                shift,
                index,
                waveform(first, second)[1],
                0.01 * peak,
                "relative L2",
                waveform(first, second)[0],
            )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    results = np.array([refine(root, grid) for grid in range(len(GRIDS))])
    source_check(root)
    passed = True
    for indices in ([0, 1, 2], [3, 4, 1, 5]):
        passed &= np.all(np.diff(results[indices], axis=0) < 0)
        print(
            "grids", indices, "decreasing", np.all(np.diff(results[indices], axis=0) < 0, axis=0)
        )
    raise SystemExit(0 if passed else 1)
