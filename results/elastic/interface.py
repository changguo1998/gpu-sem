"""Normal incidence at a density jump, before the periodic image arrives."""

import os
import runpy
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
periodic = runpy.run_path(str(root / "examples/verification/periodic/run.py"))


def _resolve_solver(binary_name: str) -> Path:
    candidates: list[Path] = []
    bin_dir_env = os.environ.get("SEM_BIN_DIR")
    if bin_dir_env:
        candidates.append(Path(bin_dir_env) / binary_name)
    candidates.append(root / "bin" / binary_name)
    candidates.append(root / "bin-debug" / binary_name)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return root / "bin" / binary_name


def run(axis, count):
    args = SimpleNamespace(
        elements=count,
        length=12000.0,
        order=4,
        duration=0.6,
        vp=5000.0,
        vs=3000.0,
        density=2500.0,
        dt=0.0025,
        output_dt=0.05,
        ranks=1,
        mode=2,
        amplitude=1.0,
        axis=axis,
    )
    points = periodic["gll_quadrature_points"](args.order)
    intervals, stride = periodic["timing"](args, points)
    periodic["write_config"](args, intervals, stride)
    Path("partitions").mkdir()
    periodic["write_partition"](args, points, 0, np.arange(count**3))
    with h5py.File("partitions/partition_0.h5", "r+") as file:
        field = file["field/cell"]
        right = slice(count**3 // 2, None)
        for key in ("density", "mass", "mu", "lambda"):
            field[key][right] = 1.5 * field[key][right]
        x = field["coords"][..., 0].ravel()
    Path("output").mkdir(parents=True, exist_ok=True)
    Path("log").mkdir(exist_ok=True)
    subprocess.run(
        [_resolve_solver("sem_solver_elastic_cuda"), "--output-dir", "output"], check=True
    )

    # Subtract the initial interface displacement from each travelling wave.
    with h5py.File("output/wavefield_map_0.h5") as wavefield_map:
        cell2output_node = np.asarray(
            wavefield_map["output_cell2output_node"], dtype=np.int64
        ).ravel()
        n_output_node = int(wavefield_map.attrs["n_output_node"])
    node_x = np.empty(n_output_node, dtype=np.float64)
    node_x[cell2output_node] = x
    distance = node_x - args.length / 2
    speed = args.vp if axis == "x" else args.vs
    wavenumber = 2 * np.pi * args.mode / args.length
    rows = []
    for step in range(stride, intervals + 1, stride):
        travel = step * args.dt * speed
        with h5py.File(f"output/record_0_{step}.h5") as file:
            values = file["displacement"][0, :, "xy".index(axis)]
        for sign in (-1, 1):
            mask = (sign * distance > 0) & (sign * distance < travel)
            if not mask.any():
                continue
            incident = np.cos(wavenumber * (distance[mask] - travel)) - 1
            basis = np.cos(wavenumber * (abs(distance[mask]) - travel)) - 1
            response = values[mask] - 1
            if sign < 0:
                response -= incident
            if not (np.all(np.isfinite(basis)) and np.all(np.isfinite(response))):
                raise RuntimeError(
                    f"Non-finite interface wavefield for axis={axis}, count={count}, step={step}"
                )
            rows.append([step, sign, basis @ response, basis @ basis, response @ response])
    if not rows:
        raise RuntimeError(
            f"No interface comparison samples collected for axis={axis}, count={count}"
        )
    rows_array = np.asarray(rows, dtype=np.float64)
    for sign, expected_amp in ((-1, -0.2), (1, 0.8)):
        subset = rows_array[rows_array[:, 1] == sign]
        basis_sq = float(np.sum(subset[:, 3]))
        if basis_sq <= 0.0:
            raise RuntimeError(f"Zero basis norm for axis={axis}, count={count}, side={sign}")
        measured_amp = float(np.sum(subset[:, 2]) / basis_sq)
        if abs(measured_amp - expected_amp) > 1.0e-3:
            raise RuntimeError(
                f"Interface amplitude mismatch axis={axis}, count={count}, side={sign}: "
                f"measured={measured_amp:.6f}, expected={expected_amp:.6f}"
            )
    np.savetxt(
        folder / f"interface-{axis}-{count}.csv",
        rows_array,
        delimiter=",",
        header="step,side,cross,basis_sq,response_sq",
    )


if __name__ == "__main__":
    for component in "xy":
        for size in (8, 12, 16):
            with tempfile.TemporaryDirectory(dir=root / "tmp") as work:
                os.chdir(work)
                try:
                    run(component, size)
                finally:
                    os.chdir(root)
