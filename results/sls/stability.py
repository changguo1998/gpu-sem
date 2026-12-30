"""P1 SLS tests with fixed receivers and no wavefield files."""

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from results.sls.station_cases import ROOT, prepare, solve

LOSSES = {"strong": (20, 30), "weak": (200, 300)}
FIRST = (6450.0, 7120.0, 7530.0)
SECOND = (13550.0, 8880.0, 8470.0)


def relative(candidate, reference):
    return float(np.linalg.norm(candidate - reference) / np.linalg.norm(reference))


def settings(quality, *, duration=4.0, interval=0.01, safety=0.5, reverse=False):
    source, receiver = (SECOND, FIRST) if reverse else (FIRST, SECOND)
    return f"""
nx_elements, ny_elements, nz_elements = 20, 16, 16
lx, ly, lz = 20000., 16000., 16000.
n_ranks = 2
source_x_m, source_y_m, source_z_m = {source}
source_force_vector = {[0.0, 1.0, 0.0] if reverse else [1.0, 0.0, 0.0]}
q_mu, q_kappa = {quality}
total_duration_s = {duration}
cfl_safety = {safety}
output_dt_s = {interval}
station_output["dt_s"] = output_dt_s
station_output["fields"] = ["displacement", "velocity", "stress"]
station_output["stations"] = [
    dict(name=f"STA{{index}}", x_m=east, y_m=north, z_m=depth)
    for index,(east,north,depth) in enumerate([{receiver}, (9250.,7350.,8150.), (11650.,8550.,7450.)])
]
"""


def run(directory, archive, backend, bits):
    started = time.monotonic()
    data = solve(directory, backend, bits)
    print("solve", archive.name, backend, bits, "seconds", round(time.monotonic() - started, 2))
    for field in ("displacement", "velocity", "stress"):
        assert np.isfinite(data[field]).all() and np.linalg.norm(data[field]) > 0
    archive.mkdir(exist_ok=True)
    shutil.copyfile(directory / f"{backend}-{bits}/stations.h5", archive / f"{backend}-{bits}.h5")
    shutil.copyfile(directory / "config.py", archive / "config.py")
    return data


def precision_check(single, double):
    for field in ("displacement", "velocity", "stress"):
        error = max(
            relative(observed, expected)
            for observed, expected in zip(
                single[field].transpose(1, 0, 2), double[field].transpose(1, 0, 2)
            )
        )
        print("FP32 vs FP64", field, error)
        assert error < 1e-3


def stability(archive):
    # Keep source-receiver offsets fixed and move all six PML entrances out by 3 km.
    padding = """
nx_elements, ny_elements, nz_elements = 26, 22, 22
lx, ly, lz = 26000., 22000., 22000.
source_x_m += 3000.
source_y_m += 3000.
source_z_m += 3000.
for station in station_output["stations"]:
    for coordinate in ("x_m","y_m","z_m"):
        station[coordinate] += 3000.
"""
    for label, quality in LOSSES.items():
        traces = []
        for stride, safety in ((1, 0.5), (2, 0.25), (4, 0.14)):
            destination = archive / f"{label}-{stride}"
            with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as work:
                directory = Path(work) / "case"
                solver_dt, actual_stride = prepare(
                    directory,
                    settings(quality, duration=32.0, interval=0.016, safety=safety) + padding,
                )
                assert actual_stride == stride and np.isclose(solver_dt, 0.016 / stride)
                double = run(directory, destination, "cuda", 64)
                traces.append(double["displacement"])
                if stride == 1:
                    precision_check(run(directory, destination, "cuda", 32), double)
        # Compare equal 8 s windows of sampled kinetic energy, including the source pulse.
        for record in sorted(archive.glob(f"{label}-*/cuda-*.h5")):
            with h5py.File(record) as stations:
                velocity = stations["velocity"][:]
                energy = np.sum(velocity.reshape(4, -1) ** 2, axis=1)
                print(record.parent.name, record.name, "window ratios", energy / energy[0])
                assert energy[-1] < 1e-4 * energy[0] and energy[-1] < energy[1]
        for index in range(traces[0].shape[1]):
            coarse, middle, fine = [values[:, index] for values in traces]
            order = np.log2(np.linalg.norm(coarse - middle) / np.linalg.norm(middle - fine))
            print(label, index, "time order", order, "coarse vs fine", relative(coarse, fine))
            assert 1.8 <= order <= 2.2


def reciprocity(archive):
    for label, quality in LOSSES.items():
        responses = []
        for reverse in (False, True):
            with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as work:
                directory = Path(work) / "case"
                prepare(directory, settings(quality, reverse=reverse))
                responses.append(
                    {
                        bits: run(directory, archive / f"{label}-{int(reverse)}", "cuda", bits)[
                            "displacement"
                        ][:, 0, 0 if reverse else 1]
                        for bits in (64, 32)
                    }
                )
        for bits, limit in ((64, 1e-8), (32, 1e-3)):
            error = relative(responses[1][bits], responses[0][bits])
            print(label, bits, "reciprocity", error)
            assert error <= limit


def parallel(archive):
    for label, quality in LOSSES.items():
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as work:
            directory = Path(work) / "case"
            prepare(directory, settings(quality))
            with h5py.File(directory / "config.h5") as config:
                source = config["source/cells/cell_ids"][0]
                receiver = config["output/stations/canonical_cell_ids"][0]
            with h5py.File(directory / "partitions/partition_0.h5") as partition:
                owned = partition["partition/local_cell_ids"][:]
                assert (source in owned) != (receiver in owned)
            for bits, limit in ((64, 1e-8), (32, 1e-3)):
                baseline = run(directory, archive / label, "cuda", bits)
                for ranks in (1, 2):
                    observed = run(directory, archive / label, ranks, bits)
                    for field in ("displacement", "velocity", "stress"):
                        error = max(
                            relative(candidate, reference)
                            for candidate, reference in zip(
                                observed[field].transpose(1, 0, 2),
                                baseline[field].transpose(1, 0, 2),
                            )
                        )
                        print(label, bits, ranks, field, "max station difference", error)
                        assert error <= limit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = {task.__name__: task for task in (stability, reciprocity, parallel)}
    parser.add_argument("task", choices=tasks)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    os.environ["SEM_BIN_DIR"] = str(ROOT / "bin-fp64")
    args.archive.mkdir(parents=True, exist_ok=True)
    (ROOT / "tmp").mkdir(exist_ok=True)
    tasks[args.task](args.archive.resolve())
