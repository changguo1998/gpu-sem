"""FP64/FP32 layered SLS benchmark with a separately sampled PyFK reference."""

import os
import resource
import runpy
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import h5py
import numpy as np

from results.sls.convergence import SLS_DIR, _check_layer_times, _require_reference_python
from results.sls.stability import precision_check, relative, run
from results.sls.station_cases import ROOT, execute, prepare

MODEL = ROOT / "examples/studies/layered-50x50x25/config.py"


def memory_samples(stop, samples):
    while not stop.wait(0.5):
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            text=True,
        )
        samples.append(int(output.strip()))


def benchmark(archive):
    os.environ["SEM_BIN_DIR"] = str(ROOT / "bin-fp64")
    os.environ["SEM_SOURCE_DEPTH_M"] = "100"
    config = runpy.run_path(str(MODEL))
    layers = config["LAYER_MODEL"].copy()
    layers[:, 4:] = [[20, 30], [200, 300]]
    settings = (
        MODEL.read_text()
        + """
n_ranks=1
output_dt_s=0.01
station_output.update(dt_s=output_dt_s,precision="float64",fields=["displacement","velocity","stress"])
q_mu=lambda depth: np.where(depth<1000.,20.,200.)
q_kappa=lambda depth: np.where(depth<1000.,30.,300.)
attenuation_reference_frequency_hz=1.
"""
    )
    archive.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as workspace:
        directory = Path(workspace) / "case"
        started = time.monotonic()
        solver_dt, stride = prepare(directory, settings)
        print(
            "preprocess seconds",
            time.monotonic() - started,
            "solver_dt",
            solver_dt,
            "stride",
            stride,
        )
        assert np.isclose(solver_dt * stride, 0.01)
        print(
            "temporary input GiB",
            sum(path.stat().st_size for path in directory.rglob("*.h5")) / 2**30,
        )
        # Extract the actual source and both layers' SLS parameters before releasing inputs.
        with (
            h5py.File(directory / "config.h5") as simulation,
            h5py.File(directory / "model.h5") as model,
        ):
            source = np.array([simulation["source"].attrs[axis] for axis in ("x", "y", "z")])
            assert source[2] == 100.0
            cells = model["field/cell"]
            assert len(cells["tau_sigma"]) == 62500
            times_sls = np.stack(
                [
                    cells["tau_" + name][[0, 2500]].reshape(2, -1, 3)[:, 0]
                    for name in ("sigma", "epsilon_mu", "epsilon_kappa")
                ],
                axis=1,
            )
            _check_layer_times({"tau_times": times_sls}, layers)
            force_time = simulation["source/stf_t"][:]
            force = simulation["source/stf_values"][:]
        records = {}
        for bits in (64, 32):
            stop = threading.Event()
            samples = []
            monitor = threading.Thread(target=memory_samples, args=(stop, samples))
            monitor.start()
            try:
                records[bits] = run(directory, archive, "cuda", bits)
            finally:
                stop.set()
                monitor.join()
            print(
                bits,
                "peak device usage MiB",
                max(samples),
                "peak child RSS KiB",
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            )
        precision_check(records[32], records[64])
    # Compare raw displacements on the five original validation windows.
    offsets = records[64]["coords"] - source
    np.testing.assert_allclose(offsets[:, 0], config["validation_offsets_m"])
    times = records[64]["time_s"]
    np.savez(
        archive / "large.npz",
        source=source,
        offsets=offsets,
        time_s=times,
        stf_t=force_time,
        stf_values=force,
        tau_times=times_sls,
    )
    np.savez(archive / "large-layers.npz", layers=layers)
    execute(
        archive, _require_reference_python(), SLS_DIR / "surface_reference.py", archive, "large"
    )
    with np.load(archive / "large-reference.npz") as reference:
        passed = True
        for index, end in enumerate(config["validation_end_times_s"]):
            window = times < end
            fine = reference["fine"][window, index]
            change = relative(reference["base"][window, index], fine)
            for bits in (64, 32):
                measured = records[bits]["displacement"][window, index]
                error = relative(measured, fine)
                correlation = np.corrcoef(measured.ravel(), fine.ravel())[0, 1]
                print(
                    bits,
                    offsets[index, 0],
                    "reference change",
                    change,
                    "L2",
                    error,
                    "correlation",
                    correlation,
                )
                passed &= change <= 0.002 and error <= 0.05 and correlation >= 0.999
        assert passed


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]).resolve())
