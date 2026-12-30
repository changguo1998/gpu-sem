"""End-to-end restart trajectory regression covering C-PML and finite-Q SLS."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from examples._shared.mesh_gen import create_regular_hex_mesh
from tools.gmsh_to_hdf5 import extract_topology, write_topology

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_TIME_S = 0.25
TOTAL_DURATION_S = 0.50


def _cuda_gpu_available() -> bool:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is not None and not visible_devices.strip():
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    completed = subprocess.run([nvidia_smi, "-L"], check=False, capture_output=True, text=True)
    return completed.returncode == 0 and "GPU " in completed.stdout


def _resolve_bin_dir() -> Path:
    configured = os.environ.get("SEM_BIN_DIR")
    if configured:
        return Path(configured)
    debug_dir = PROJECT_ROOT / "bin-debug"
    return debug_dir if debug_dir.is_dir() else PROJECT_ROOT / "bin"


def _write_case_config(case_dir: Path, stations_only: bool = False) -> None:
    """Write a small full-space C-PML + finite-Q SLS config with mid-run checkpointing."""
    output_dt_s = 0.05
    config_text = f"""
import numpy as np

title = "restart_trajectory"

nx_elements = 6
ny_elements = 6
nz_elements = 6
lx = 6000.0
ly = 6000.0
lz = 6000.0
polynomial_order = 2

output_dt_s = {output_dt_s:.12f}
total_duration_s = {TOTAL_DURATION_S:.12f}
cfl_safety = 0.4
log_stride = 100
restart_dt_s = {CHECKPOINT_TIME_S:.12f}

snapshot_precision = "float64"
storage_limit_gb = 10.0
n_ranks = 2

pml_thickness = {{
    "xmin": 2,
    "xmax": 2,
    "ymin": 2,
    "ymax": 2,
    "zmin": 2,
    "zmax": 2,
}}

source_x_m = 3000.0
source_y_m = 3000.0
source_z_m = 3000.0
source_force_vector = [1.0, 0.0, 0.0]
source_force_amplitude_n = 1.0e16
f0_for_pml_hz = 2.0

wavefield_output = {{
    "enabled": {not stations_only},
    "fields": [
        "displacement",
        "velocity",
        "acceleration",
        "strain",
        "stress",
        "rotation",
        "divergence",
        "pressure",
    ],
    "dt_s": {output_dt_s:.12f},
    "precision": "float64",
    "include_pml": True,
}}

station_output = {{
    "enabled": True,
    "fields": [
        "displacement",
        "velocity",
        "acceleration",
        "strain",
        "stress",
        "rotation",
        "divergence",
        "pressure",
    ],
    "dt_s": {output_dt_s:.12f},
    "precision": "float64",
    "stations": [
        {{"name": "STA_INT", "x_m": 2500.0, "y_m": 2600.0, "z_m": 2700.0}},
        {{"name": "STA_FACE", "x_m": 3000.0, "y_m": 2500.0, "z_m": 2500.0}},
    ],
}}

q_mu = 20.0
q_kappa = 20.0
n_sls = 3


def stf_func(time_s):
    frequency_hz = 2.0
    peak_time_s = 0.2
    phase = np.pi * frequency_hz * (time_s - peak_time_s)
    return source_force_amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))


def vp_m_s(x_m, y_m, z_m):
    return 5000.0


def vs_m_s(x_m, y_m, z_m):
    return 3000.0


def density_kg_m3(x_m, y_m, z_m):
    return 2700.0
"""
    (case_dir / "config.py").write_text(config_text.lstrip(), encoding="utf-8")


def _prepare_case(case_dir: Path, stations_only: bool = False) -> tuple[float, int, int]:
    """Generate mesh and run Python preprocessing once for a test workspace."""
    case_dir.mkdir(parents=True, exist_ok=True)
    mesh = create_regular_hex_mesh(6, 6, 6, 6000.0, 6000.0, 6000.0)
    write_topology(str(case_dir / "model.h5"), extract_topology(mesh))
    _write_case_config(case_dir, stations_only)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    subprocess.run(
        [sys.executable, "-m", "preprocess"],
        cwd=case_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    with h5py.File(case_dir / "config.h5", "r") as config_file:
        if stations_only:
            assert not config_file["output/wavefield"].attrs["enabled"]
            assert config_file["output/stations"].attrs["precision"] == "float64"
        actual_dt_s = float(config_file["simulation"].attrs["solver_dt"])
        actual_nsteps = int(config_file["simulation"].attrs["nsteps"])
        actual_stride = int(config_file["simulation"].attrs["snapshot_stride"])
        actual_restart_dt_s = float(config_file["simulation"].attrs["restart_dt_s"])
    checkpoint_step = max(1, round(actual_restart_dt_s / actual_dt_s))
    assert 0 < checkpoint_step < actual_nsteps - actual_stride
    return actual_dt_s, actual_nsteps, checkpoint_step


def _copy_inputs(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for item_name in ("model.h5", "config.h5", "partitions"):
        source_path = source_dir / item_name
        target_path = target_dir / item_name
        if source_path.is_dir():
            shutil.copytree(source_path, target_path)
        else:
            shutil.copy2(source_path, target_path)
    (target_dir / "log").mkdir(parents=True, exist_ok=True)
    (target_dir / "output").mkdir(parents=True, exist_ok=True)


def _set_nsteps(config_path: Path, nsteps: int) -> None:
    with h5py.File(config_path, "r+") as config_file:
        config_file["simulation"].attrs["nsteps"] = int(nsteps)


def _solver_command(solver_path: Path, backend: str, resume: bool) -> list[str]:
    command: list[str] = []
    if backend == "mpi":
        mpirun = shutil.which("mpirun")
        if mpirun is None:
            pytest.skip("mpirun is unavailable")
        command.extend([mpirun, "-n", "2"])
    command.extend([str(solver_path), "--output-dir", "output"])
    if resume:
        command.append("--resume")
    return command


def _assert_restart_state(
    restart_path: Path, *, expected_step: int, expected_time_s: float, expect_sls: bool
) -> None:
    assert restart_path.is_file(), f"missing restart file: {restart_path}"
    with h5py.File(restart_path, "r") as restart_file:
        assert int(restart_file.attrs["step"]) == expected_step
        assert float(restart_file.attrs["time_s"]) == pytest.approx(
            expected_time_s, rel=1.0e-6, abs=1.0e-9
        )
        required_names = [
            "displacement",
            "velocity",
            "acceleration",
            "pml_damping",
            "pml_displ_old",
            "pml_displ_new",
            "rmemory_displ",
            "rmemory_strain",
        ]
        if expect_sls:
            required_names.extend(["rmemory_sls", "sls_strain_old"])
        for dataset_name in required_names:
            assert dataset_name in restart_file, f"{restart_path} missing {dataset_name}"
            values = np.asarray(restart_file[dataset_name], dtype=np.float64)
            assert values.size > 0
            assert np.all(np.isfinite(values)), f"{restart_path}:{dataset_name} has non-finite"
            assert np.any(values != 0.0), f"{restart_path}:{dataset_name} is all zeros"


def _record_map(record_dir: Path) -> dict[tuple[int, int], Path]:
    records: dict[tuple[int, int], Path] = {}
    for path in sorted(record_dir.glob("record_*_*.h5")):
        parts = path.stem.split("_")
        records[(int(parts[1]), int(parts[2]))] = path
    return records


@pytest.mark.parametrize(
    ("physics", "backend"),
    [("elastic", "mpi"), ("viscoelastic", "mpi"), ("elastic", "cuda"), ("viscoelastic", "cuda")],
)
def test_resume_matches_continuous_trajectory(tmp_path: Path, physics: str, backend: str) -> None:
    """Resuming from a mid-run C-PML (+ SLS) checkpoint reproduces the continuous run."""
    _check_trajectory(tmp_path, physics, backend, _resolve_bin_dir(), stations_only=False)


def _check_trajectory(
    tmp_path: Path, physics: str, backend: str, bin_dir: Path, *, stations_only: bool
) -> None:
    solver_path = bin_dir / f"sem_solver_{physics}_{backend}"
    if not solver_path.is_file():
        pytest.skip(f"solver binary not built: {solver_path}")
    if backend == "cuda" and not _cuda_gpu_available():
        pytest.skip("CUDA GPU is unavailable")
    if backend == "mpi" and shutil.which("mpirun") is None:
        pytest.skip("mpirun is unavailable")

    base_dir = tmp_path / "prepared"
    solver_dt_s, total_steps, checkpoint_step = _prepare_case(base_dir, stations_only)
    continuous_dir = tmp_path / "continuous"
    resumed_dir = tmp_path / "resumed"
    _copy_inputs(base_dir, continuous_dir)
    _copy_inputs(base_dir, resumed_dir)
    if stations_only:
        # The uninterrupted baseline needs no checkpoint.
        with h5py.File(continuous_dir / "config.h5", "r+") as config:
            config["simulation"].attrs["restart_dt_s"] = 0.0
            config["simulation"].attrs["restart_stride"] = 0

    subprocess.run(
        _solver_command(solver_path, backend, resume=False),
        cwd=continuous_dir,
        check=True,
        capture_output=True,
        text=True,
    )

    _set_nsteps(resumed_dir / "config.h5", checkpoint_step + 1)
    subprocess.run(
        _solver_command(solver_path, backend, resume=False),
        cwd=resumed_dir,
        check=True,
        capture_output=True,
        text=True,
    )

    expected_ranks = [0, 1] if backend == "mpi" else [0]
    for rank_index in expected_ranks:
        _assert_restart_state(
            resumed_dir / "output" / f"restart_{rank_index}.h5",
            expected_step=checkpoint_step,
            expected_time_s=float(checkpoint_step) * solver_dt_s,
            expect_sls=(physics == "viscoelastic"),
        )

    if stations_only:
        for directory in (continuous_dir, resumed_dir):
            assert not list((directory / "output").glob("record_*"))
            assert not list((directory / "output").glob("wavefield_map_*"))
    for stale_record in (resumed_dir / "output").glob("record_*_*.h5"):
        stale_record.unlink()

    # Inject a bogus stale sample beyond checkpoint_step into each shard to prove truncation.
    for shard_path in sorted((resumed_dir / "output").glob(".stations_rank_*.h5")):
        with h5py.File(shard_path, "r+") as shard_file:
            old_steps = np.asarray(shard_file["steps"], dtype=np.int32)
            old_times = np.asarray(shard_file["time_s"], dtype=np.float64)
            new_steps = np.append(old_steps, np.int32(checkpoint_step + 1))
            new_times = np.append(old_times, float(checkpoint_step + 1) * solver_dt_s)
            del shard_file["steps"]
            del shard_file["time_s"]
            shard_file.create_dataset("steps", data=new_steps, compression=None)
            shard_file.create_dataset("time_s", data=new_times, compression=None)
            for field_name in (
                "displacement",
                "velocity",
                "acceleration",
                "strain",
                "stress",
                "rotation",
                "divergence",
                "pressure",
            ):
                if field_name not in shard_file:
                    continue
                old_arr = np.asarray(shard_file[field_name], dtype=np.float64)
                bogus = np.full((1,) + old_arr.shape[1:], 1.0e9, dtype=np.float64)
                del shard_file[field_name]
                shard_file.create_dataset(
                    field_name, data=np.concatenate([old_arr, bogus], axis=0), compression=None
                )

    _set_nsteps(resumed_dir / "config.h5", total_steps)
    subprocess.run(
        _solver_command(solver_path, backend, resume=True),
        cwd=resumed_dir,
        check=True,
        capture_output=True,
        text=True,
    )

    continuous_records = _record_map(continuous_dir / "output")
    resumed_records = _record_map(resumed_dir / "output")
    assert all(step > checkpoint_step for _rank, step in resumed_records)
    expected_keys = {
        (rank_index, step) for rank_index, step in continuous_records if step > checkpoint_step
    }
    if stations_only:
        assert not continuous_records and not resumed_records
        assert not list((resumed_dir / "output").glob("wavefield_map_*"))
    else:
        assert expected_keys, "expected post-checkpoint snapshot records"
    assert set(resumed_records) == expected_keys

    worst_rel_l2 = 0.0
    worst_max_abs = 0.0
    for key in sorted(expected_keys):
        with (
            h5py.File(continuous_records[key], "r") as continuous_file,
            h5py.File(resumed_records[key], "r") as resumed_file,
        ):
            dataset_names = sorted(continuous_file.keys())
            assert dataset_names == sorted(resumed_file.keys())
            for dataset_name in dataset_names:
                continuous_values = np.asarray(continuous_file[dataset_name], dtype=np.float64)
                resumed_values = np.asarray(resumed_file[dataset_name], dtype=np.float64)
                assert resumed_values.shape == continuous_values.shape
                assert np.all(np.isfinite(resumed_values))
                assert np.any(resumed_values != 0.0)

                difference = resumed_values - continuous_values
                max_abs_diff = float(np.max(np.abs(difference)))
                reference_norm = float(np.linalg.norm(continuous_values))
                rel_l2 = float(np.linalg.norm(difference) / reference_norm)
                worst_rel_l2 = max(worst_rel_l2, rel_l2)
                worst_max_abs = max(worst_max_abs, max_abs_diff)

                if backend == "mpi":
                    assert np.array_equal(resumed_values, continuous_values), (
                        f"{physics}/{backend} {key} {dataset_name}: "
                        f"rel_l2={rel_l2:.3e} max_abs={max_abs_diff:.3e}"
                    )
                else:
                    assert rel_l2 < 1.0e-5, (
                        f"{physics}/{backend} {key} {dataset_name}: "
                        f"rel_l2={rel_l2:.3e} max_abs={max_abs_diff:.3e}"
                    )

    # Also verify stations.h5 continuity and truncation of the injected post-checkpoint row.
    with (
        h5py.File(continuous_dir / "output" / "stations.h5", "r") as cont_sta,
        h5py.File(resumed_dir / "output" / "stations.h5", "r") as res_sta,
    ):
        np.testing.assert_array_equal(res_sta["steps"][:], cont_sta["steps"][:])
        np.testing.assert_array_equal(res_sta["time_s"][:], cont_sta["time_s"][:])
        assert np.any(res_sta["steps"][:] > checkpoint_step)
        for field_name in (
            "displacement",
            "velocity",
            "acceleration",
            "strain",
            "stress",
            "rotation",
            "divergence",
            "pressure",
        ):
            cont_val = np.asarray(cont_sta[field_name], dtype=np.float64)
            res_val = np.asarray(res_sta[field_name], dtype=np.float64)
            assert res_val.shape == cont_val.shape
            assert np.isfinite(res_val).all()
            if stations_only:
                after = cont_sta["steps"][:] > checkpoint_step
                difference = res_val[after] - cont_val[after]
                reference_norm = np.linalg.norm(cont_val[after])
                assert reference_norm > 0
                error = float(np.linalg.norm(difference) / reference_norm)
                assert error < 1e-5
                worst_rel_l2 = max(worst_rel_l2, error)
                worst_max_abs = max(worst_max_abs, float(np.max(np.abs(difference))))
            if backend == "mpi":
                assert np.array_equal(res_val, cont_val)
            else:
                rel = float(np.linalg.norm(res_val - cont_val) / np.linalg.norm(cont_val))
                assert rel < 1.0e-5

    print(
        f"RESTART_DIFF {physics} {backend} bin={bin_dir.name} "
        f"worst_rel_l2={worst_rel_l2:.6e} worst_max_abs={worst_max_abs:.6e}"
    )


if __name__ == "__main__":
    for binary_directory in ("bin-fp64", "bin"):
        for backend_name in ("cuda", "mpi"):
            with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tmp") as work:
                _check_trajectory(
                    Path(work),
                    "viscoelastic",
                    backend_name,
                    PROJECT_ROOT / binary_directory,
                    stations_only=True,
                )
