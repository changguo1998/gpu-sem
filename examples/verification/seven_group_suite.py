#!/usr/bin/env python3
"""Unified standalone driver for the seven-group FP64 scientific verification suite.

Automates the end-to-end execution of all seven verification groups, including
the HDF5-backed CLI runs that previously depended on temporary orchestration
scripts:
  1.  Global elastic stiffness operator (2x2x2 free cube, full 2187x2187
      spectrum, rigid-body subspace projection, 1-rank vs 2-rank matrix diff).
  2.  Actual source loading total force & torque (Python & C++ locators x
      1 & 2 ranks x 5 topological source positions = 20 solver runs).
  3.  Full forward source-receiver reciprocity (examples/verification/reciprocity).
  4a. Elastic external work & discrete energy balance (8x8x8 free cube).
  4b. Viscoelastic 3-mechanism SLS material-point branch energy & dissipation.
  4c. Viscoelastic 3D periodic standing-wave energy balance & --resume cross-check.
  5.  Strict free-surface point force to buried receiver Lamb (surface-lamb).
  6.  Continuous variable-coefficient order-5 elastic MMS (preprocess sampling
      check + zero-body-force --resume cross-check).
  7.  Two-layer Love & Rayleigh fundamental modes (layered-surface-waves).

Usage:
  python examples/verification/seven_group_suite.py --check
  python examples/verification/seven_group_suite.py --group all
  python examples/verification/seven_group_suite.py --group 1,2,4a,4b,4c,6
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.mesh_gen import create_rectilinear_hex_mesh  # noqa: E402
from examples.verification.reciprocity.run import build_free_cube, write_partitions  # noqa: E402
from preprocess.attenuation import (  # noqa: E402
    compute_tau_from_q,
    compute_unrelaxed_modulus_scale,
)
from preprocess.config_writer import write_config  # noqa: E402
from preprocess.gll_geometry import compute_gll_geometry  # noqa: E402
from preprocess.model_loader import load_and_interpolate  # noqa: E402
from preprocess.source_locator import locate_source  # noqa: E402
from preprocess.topology_reader import TopologyData  # noqa: E402
from tools.gmsh_to_hdf5 import extract_topology  # noqa: E402

GROUP_ORDER = ("1", "2", "3", "4a", "4b", "4c", "5", "6", "7")


def _resolve_mpi_launcher() -> list[str]:
    return ["mpirun", "-np"]


def _make_tmp_dir(prefix: str) -> Path:
    tmp_parent = PROJECT_ROOT / "tmp"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=tmp_parent, prefix=prefix))


def _write_model_for_source_locator(
    model_path: Path,
    topology: TopologyData,
    fields: dict[str, np.ndarray],
    boundary_tag: np.ndarray,
) -> None:
    """Append /field/cell/{coords,is_pml} and /field/surface/boundary_tag to model.h5."""
    with h5py.File(model_path, "a") as model_file:
        cell_group = model_file.require_group("field/cell")
        for dataset_name in ("coords", "is_pml"):
            if dataset_name in cell_group:
                del cell_group[dataset_name]
        cell_group.create_dataset("coords", data=fields["coords"], compression=None)
        cell_group.create_dataset(
            "is_pml", data=fields["is_pml"].astype(np.int8), compression=None
        )
        surface_group = model_file.require_group("field/surface")
        if "boundary_tag" in surface_group:
            del surface_group["boundary_tag"]
        surface_group.create_dataset("boundary_tag", data=boundary_tag, compression=None)


def _write_zero_source_config(
    config_path: Path,
    *,
    title: str,
    polynomial_order: int,
    nx_elements: int,
    ny_elements: int,
    nz_elements: int,
    domain_bounds: tuple[float, float, float, float, float, float],
    solver_dt: float,
    nsteps: int,
    snapshot_stride: int,
    wavefield_fields: str,
    wavefield_enabled: bool = True,
    restart_dt_s: float = 0.0,
) -> None:
    """Write a minimal FP64 config.h5 with zero point-source weights."""
    ngll = polynomial_order + 1
    xmin_m, xmax_m, ymin_m, ymax_m, zmin_m, zmax_m = domain_bounds
    with h5py.File(config_path, "w") as config_file:
        sim_group = config_file.create_group("simulation")
        sim_group.attrs.update(
            title=title,
            polynomial_order=int(polynomial_order),
            solver_dt=float(solver_dt),
            output_dt_s=float(solver_dt * snapshot_stride),
            snapshot_stride=int(snapshot_stride),
            nsteps=int(nsteps),
            cfl_safety=0.5,
            snapshot_precision="float64",
            restart_dt_s=float(restart_dt_s),
            log_stride=int(max(1, nsteps)),
            nx_elements=int(nx_elements),
            ny_elements=int(ny_elements),
            nz_elements=int(nz_elements),
        )
        config_file.create_group("output/wavefield").attrs.update(
            enabled=int(wavefield_enabled),
            dt_s=float(solver_dt * snapshot_stride),
            stride=int(snapshot_stride),
            precision="float64",
            include_pml=1,
            fields=wavefield_fields,
        )
        config_file.create_group("domain").attrs.update(
            xmin=float(xmin_m),
            xmax=float(xmax_m),
            ymin=float(ymin_m),
            ymax=float(ymax_m),
            zmin=float(zmin_m),
            zmax=float(zmax_m),
        )
        source_group = config_file.create_group("source")
        source_group.attrs.update(x=0.0, y=0.0, z=0.0)
        source_group.create_dataset(
            "stf_t", data=np.arange(nsteps, dtype=np.float64) * solver_dt, compression=None
        )
        source_group.create_dataset(
            "stf_values", data=np.zeros(nsteps, dtype=np.float64), compression=None
        )
        source_cells = source_group.create_group("cells")
        source_cells.create_dataset(
            "cell_ids", data=np.array([0], dtype=np.int64), compression=None
        )
        source_cells.create_dataset(
            "weights", data=np.zeros((1, ngll**3), dtype=np.float64), compression=None
        )


def _require_file(path: Path, hint: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required binary: {path} ({hint})")
    return path


def _run_cmd(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None):
    return subprocess.run(command, cwd=cwd, env=env, check=True, capture_output=True, text=True)


def run_group_1(build_dir: Path) -> bool:
    """Group 1: Full 2187x2187 stiffness assembly, spectrum, rigid-body projection, 1 vs 2 rank."""
    verifier = _require_file(
        build_dir / "tests/test_global_stiffness",
        "build with: bash scripts/build.sh --debug --fp64",
    )
    work_dir = _make_tmp_dir("group1_stiffness_")
    try:
        topology, fields, boundary_tag, _domain_bounds = build_free_cube(
            work_dir, nx_elements=2, cell_size_m=100.0, polynomial_order=4
        )
        part_1rank = work_dir / "partitions_r1"
        part_2rank = work_dir / "partitions_r2"
        write_partitions(
            part_1rank, topology, fields, boundary_tag, 5, np.zeros(8, dtype=np.int32)
        )
        write_partitions(
            part_2rank,
            topology,
            fields,
            boundary_tag,
            5,
            np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32),
        )
        matrix_path = work_dir / "stiffness_1rank.bin"
        result_1rank = _run_cmd(
            [str(verifier), "--verify-dir", str(part_1rank), "--save-matrix", str(matrix_path)]
        )
        result_2rank = _run_cmd(
            [
                *_resolve_mpi_launcher(),
                "2",
                str(verifier),
                "--verify-dir",
                str(part_2rank),
                "--compare-matrix",
                str(matrix_path),
            ]
        )
        print("=== Group 1 Global Elastic Stiffness Operator (Full 2187x2187) ===")
        print("--- 1 rank ---")
        print(result_1rank.stdout.strip())
        print("--- 2 ranks ---")
        print(result_2rank.stdout.strip())
        print("  verdict=PASS")
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _read_dedup_acceleration_and_mass(
    part_dir: Path, output_dir: Path, n_ranks: int, step: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Read deduplicated global node coords, mass, and acceleration at *step*."""
    global_coords: dict[int, np.ndarray] = {}
    global_mass: dict[int, float] = {}
    global_accel: dict[int, np.ndarray] = {}
    max_shared_diff = 0.0

    for rank in range(n_ranks):
        with h5py.File(part_dir / f"partition_{rank}.h5", "r") as part_file:
            cell_coords = np.asarray(part_file["field/cell/coords"], dtype=np.float64).reshape(
                -1, 3
            )
            cell_mass = np.asarray(part_file["field/cell/mass"], dtype=np.float64).ravel()
            local_to_global = np.asarray(
                part_file["field/cell/local_cell2global_node"], dtype=np.int64
            ).ravel()
        for local_idx, global_id in enumerate(local_to_global):
            gid = int(global_id)
            global_mass[gid] = global_mass.get(gid, 0.0) + float(cell_mass[local_idx])
            if gid not in global_coords:
                global_coords[gid] = cell_coords[local_idx]

        with (
            h5py.File(output_dir / f"wavefield_map_{rank}.h5", "r") as map_file,
            h5py.File(output_dir / f"record_{rank}_{step}.h5", "r") as rec_file,
        ):
            output_node_global_ids = np.asarray(
                map_file["output_node_global_ids"], dtype=np.int64
            ).ravel()
            accel_values = np.asarray(rec_file["acceleration"][0], dtype=np.float64)
        for idx, global_id in enumerate(output_node_global_ids):
            gid = int(global_id)
            if gid in global_accel:
                diff = float(np.max(np.abs(global_accel[gid] - accel_values[idx])))
                max_shared_diff = max(max_shared_diff, diff)
            else:
                global_accel[gid] = accel_values[idx]

    ordered_ids = sorted(global_accel)
    coords_arr = np.vstack([global_coords[gid] for gid in ordered_ids])
    mass_arr = np.array([global_mass[gid] for gid in ordered_ids], dtype=np.float64)
    accel_arr = np.vstack([global_accel[gid] for gid in ordered_ids])
    return coords_arr, mass_arr, accel_arr, max_shared_diff


def run_group_2(build_dir: Path, bin_dir: Path) -> bool:
    """Group 2: Python and C++ source loading force/torque recovery across 20 solver runs."""
    cpp_locator = _require_file(
        build_dir / "tests/test_source_force_torque",
        "build with: bash scripts/build.sh --debug --fp64",
    )
    solver_bin = _require_file(
        bin_dir / "sem_solver_elastic_mpi", "build with: bash scripts/build.sh --fp64"
    )

    force_vector = np.array([2.0, -3.0, 5.0], dtype=np.float64)
    force_norm = float(np.linalg.norm(force_vector))
    reference_length_m = 200.0
    solver_dt = 0.001
    nsteps = 2
    stf_t = np.arange(nsteps, dtype=np.float64) * solver_dt
    stf_values = np.array([1.0, 0.0], dtype=np.float64)
    force_tol = 1.0e-10
    torque_tol = 1.0e-10
    shared_tol = 1.0e-13

    cases = [
        ("interior", np.array([37.0, 41.0, 63.0], dtype=np.float64), 1, False),
        ("face", np.array([100.0, 41.0, 63.0], dtype=np.float64), 2, False),
        ("edge", np.array([100.0, 100.0, 63.0], dtype=np.float64), 4, False),
        ("center_vertex", np.array([100.0, 100.0, 100.0], dtype=np.float64), 8, False),
        ("surface_vertex", np.array([100.0, 100.0, 0.0], dtype=np.float64), 4, True),
    ]

    work_dir = _make_tmp_dir("group2_source_")
    try:
        topology, fields, boundary_tag, domain_bounds = build_free_cube(
            work_dir, nx_elements=2, cell_size_m=100.0, polynomial_order=4
        )
        model_path = work_dir / "model.h5"
        _write_model_for_source_locator(model_path, topology, fields, boundary_tag)

        part_dirs = {1: work_dir / "partitions_r1", 2: work_dir / "partitions_r2"}
        write_partitions(
            part_dirs[1], topology, fields, boundary_tag, 5, np.zeros(8, dtype=np.int32)
        )
        write_partitions(
            part_dirs[2],
            topology,
            fields,
            boundary_tag,
            5,
            np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32),
        )

        # Control runs (zero STF) for 1 and 2 ranks.
        ctrl_config = work_dir / "config_ctrl.h5"
        _write_zero_source_config(
            ctrl_config,
            title="group2_ctrl",
            polynomial_order=4,
            nx_elements=2,
            ny_elements=2,
            nz_elements=2,
            domain_bounds=(0.0, 200.0, 0.0, 200.0, 0.0, 200.0),
            solver_dt=solver_dt,
            nsteps=nsteps,
            snapshot_stride=1,
            wavefield_fields="acceleration",
        )
        ctrl_accel: dict[int, np.ndarray] = {}
        for n_ranks in (1, 2):
            ctrl_out = work_dir / f"ctrl_r{n_ranks}"
            ctrl_out.mkdir(parents=True, exist_ok=True)
            command = [
                str(solver_bin),
                "--config",
                str(ctrl_config),
                "--partitions-dir",
                str(part_dirs[n_ranks]),
                "--output-dir",
                str(ctrl_out),
            ]
            if n_ranks > 1:
                command = [*_resolve_mpi_launcher(), str(n_ranks), *command]
            _run_cmd(command)
            _coords, _mass, accel_arr, shared_diff = _read_dedup_acceleration_and_mass(
                part_dirs[n_ranks], ctrl_out, n_ranks, step=0
            )
            max_ctrl = float(np.max(np.abs(accel_arr)))
            if max_ctrl != 0.0 or shared_diff > shared_tol:
                raise RuntimeError(
                    f"Non-zero control acceleration ({max_ctrl}) or shared diff ({shared_diff})"
                )
            ctrl_accel[n_ranks] = accel_arr

        print("=== Group 2 Actual Source Loading Total Force & Torque (20 runs) ===")
        all_passed = True
        for label, source_xyz, expected_cells, is_surface in cases:
            # Python locator config
            py_loc = locate_source(
                topology, source_xyz, fields["coords"], boundary_tag, 4, is_pml=fields["is_pml"]
            )
            py_weight_sum = float(np.sum(py_loc["weights"]))
            if py_loc["n_src_cell"] != expected_cells or abs(py_weight_sum - 1.0) > 1.0e-13:
                all_passed = False
                raise RuntimeError(
                    f"Python locator mismatch at {label}: cells={py_loc['n_src_cell']} "
                    f"(expected {expected_cells}), weight_sum={py_weight_sum}"
                )
            py_cfg_path = work_dir / f"config_py_{label}.h5"
            cfg_obj = SimpleNamespace(
                title=f"group2_py_{label}",
                polynomial_order=4,
                cfl_safety=0.5,
                storage_limit_gb=1.0,
                nx_elements=2,
                ny_elements=2,
                nz_elements=2,
                pml_thickness={},
                n_ranks=1,
                log_stride=1,
                restart_dt_s=0.0,
                source_force_vector=force_vector.tolist(),
                source_force_amplitude_n=1.0,
                snapshot_precision="float64",
                wavefield_output={
                    "enabled": True,
                    "fields": ["acceleration"],
                    "dt_s": solver_dt,
                    "precision": "float64",
                    "include_pml": True,
                },
                station_output={"enabled": False},
            )
            write_config(
                str(py_cfg_path),
                cfg_obj,
                domain_bounds,
                stf_t,
                stf_values,
                source_xyz,
                py_loc,
                solver_dt=solver_dt,
                snapshot_stride=1,
                wavefield_stride=1,
                station_stride=0,
                nsteps=nsteps,
            )

            # C++ locator config
            cpp_cfg_path = work_dir / f"config_cpp_{label}.h5"
            cpp_cmd = [
                str(cpp_locator),
                "--model",
                str(model_path),
                "--config-out",
                str(cpp_cfg_path),
                "--src-x",
                str(source_xyz[0]),
                "--src-y",
                str(source_xyz[1]),
                "--src-z",
                str(source_xyz[2]),
                "--force",
                str(force_vector[0]),
                str(force_vector[1]),
                str(force_vector[2]),
                "--dt",
                str(solver_dt),
                "--nsteps",
                str(nsteps),
            ]
            if is_surface:
                cpp_cmd.append("--strict-surface")
            cpp_res = _run_cmd(cpp_cmd)
            cpp_stdout = cpp_res.stdout.strip()
            tokens = dict(item.split("=", 1) for item in cpp_stdout.split() if "=" in item)
            cpp_n_cells = int(tokens["n_src_cell"])
            cpp_weight_sum = float(tokens["weight_sum"])
            cpp_cell_ids = [int(cid) for cid in tokens["cell_ids"].split(",") if cid]
            if cpp_n_cells != expected_cells or abs(cpp_weight_sum - 1.0) > 1.0e-13:
                all_passed = False
                raise RuntimeError(f"C++ locator mismatch at {label}: {cpp_stdout}")
            if is_surface and sorted(cpp_cell_ids) != [0, 1, 2, 3]:
                all_passed = False
                raise RuntimeError(
                    f"C++ strict-surface cell_ids mismatch at {label}: {cpp_cell_ids}"
                )
            if is_surface:
                # Also verify C++ z=0.0 without --strict-surface hits the exact same 4 cells.
                cpp_z0_cfg = work_dir / f"config_cpp_{label}_z0.h5"
                cpp_z0_res = _run_cmd(
                    [
                        str(cpp_locator),
                        "--model",
                        str(model_path),
                        "--config-out",
                        str(cpp_z0_cfg),
                        "--src-x",
                        str(source_xyz[0]),
                        "--src-y",
                        str(source_xyz[1]),
                        "--src-z",
                        str(source_xyz[2]),
                        "--force",
                        str(force_vector[0]),
                        str(force_vector[1]),
                        str(force_vector[2]),
                        "--dt",
                        str(solver_dt),
                        "--nsteps",
                        str(nsteps),
                    ]
                )
                z0_tokens = dict(
                    item.split("=", 1) for item in cpp_z0_res.stdout.strip().split() if "=" in item
                )
                z0_cell_ids = [int(cid) for cid in z0_tokens["cell_ids"].split(",") if cid]
                z0_weight_sum = float(z0_tokens["weight_sum"])
                if (
                    sorted(z0_cell_ids) != sorted(cpp_cell_ids)
                    or abs(z0_weight_sum - 1.0) > 1.0e-13
                ):
                    all_passed = False
                    raise RuntimeError(
                        f"C++ z=0 vs strict-surface mismatch: {cpp_z0_res.stdout.strip()}"
                    )

            row_metrics: list[str] = []
            for path_name, cfg_path in (("py", py_cfg_path), ("cpp", cpp_cfg_path)):
                for n_ranks in (1, 2):
                    out_dir = work_dir / f"out_{path_name}_{label}_r{n_ranks}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    command = [
                        str(solver_bin),
                        "--config",
                        str(cfg_path),
                        "--partitions-dir",
                        str(part_dirs[n_ranks]),
                        "--output-dir",
                        str(out_dir),
                    ]
                    if n_ranks > 1:
                        command = [*_resolve_mpi_launcher(), str(n_ranks), *command]
                    _run_cmd(command)
                    coords_arr, mass_arr, accel_arr, shared_diff = (
                        _read_dedup_acceleration_and_mass(
                            part_dirs[n_ranks], out_dir, n_ranks, step=0
                        )
                    )
                    nodal_force = mass_arr[:, None] * (accel_arr - ctrl_accel[n_ranks])
                    total_force = np.sum(nodal_force, axis=0)
                    total_torque = np.sum(np.cross(coords_arr, nodal_force), axis=0)
                    expected_torque = np.cross(source_xyz, force_vector)
                    force_err = float(np.linalg.norm(total_force - force_vector) / force_norm)
                    torque_err = float(
                        np.linalg.norm(total_torque - expected_torque)
                        / (reference_length_m * force_norm)
                    )
                    passed = (
                        force_err <= force_tol
                        and torque_err <= torque_tol
                        and shared_diff <= shared_tol
                    )
                    all_passed = all_passed and passed
                    row_metrics.append(
                        f"{path_name}-r{n_ranks}=({force_err:.3e}/{torque_err:.3e})"
                    )
            print(f"  {label:14s} cells={expected_cells} " + " ".join(row_metrics))

        print(f"  verdict={'PASS' if all_passed else 'FAIL'}")
        return all_passed
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_group_4a(build_dir: Path, bin_dir: Path) -> bool:
    """Group 4A: Elastic external work & discrete energy balance on 8x8x8 free cube."""
    verifier = _require_file(
        build_dir / "tests/test_elastic_work", "build with: bash scripts/build.sh --debug --fp64"
    )
    solver_bin = _require_file(
        bin_dir / "sem_solver_elastic_mpi", "build with: bash scripts/build.sh --fp64"
    )
    work_dir = _make_tmp_dir("group4a_work_")
    try:
        polynomial_order = 4
        nx_elements = 8
        solver_dt = 0.0005
        nsteps = 2001
        cutoff_step = 800
        pulse_duration_s = 0.4
        source_xyz = np.array([137.0, 241.0, 363.0], dtype=np.float64)
        force_vector = [2.0, -3.0, 5.0]

        topology, fields, boundary_tag, domain_bounds = build_free_cube(
            work_dir, nx_elements=nx_elements, cell_size_m=100.0, polynomial_order=polynomial_order
        )
        part_dir = work_dir / "partitions"
        write_partitions(
            part_dir,
            topology,
            fields,
            boundary_tag,
            polynomial_order + 1,
            np.zeros(topology.n_cell, dtype=np.int32),
        )
        source_loc = locate_source(
            topology,
            source_xyz,
            fields["coords"],
            boundary_tag,
            polynomial_order,
            is_pml=fields["is_pml"],
        )
        stf_t = np.arange(nsteps, dtype=np.float64) * solver_dt
        stf_values = np.where(
            (stf_t > 0.0) & (stf_t < pulse_duration_s),
            np.sin(np.pi * stf_t / pulse_duration_s) ** 4,
            0.0,
        )
        stf_values[0] = 0.0
        stf_values[cutoff_step:] = 0.0

        cfg_obj = SimpleNamespace(
            title="group4a_elastic_work",
            polynomial_order=polynomial_order,
            cfl_safety=0.5,
            storage_limit_gb=1.0,
            nx_elements=nx_elements,
            ny_elements=nx_elements,
            nz_elements=nx_elements,
            pml_thickness={},
            n_ranks=1,
            log_stride=nsteps,
            restart_dt_s=0.0,
            source_force_vector=force_vector,
            source_force_amplitude_n=1.0,
            snapshot_precision="float64",
            wavefield_output={
                "enabled": True,
                "fields": ["displacement"],
                "dt_s": solver_dt,
                "precision": "float64",
                "include_pml": True,
            },
            station_output={"enabled": False},
        )
        config_path = work_dir / "config.h5"
        write_config(
            str(config_path),
            cfg_obj,
            domain_bounds,
            stf_t,
            stf_values,
            source_xyz,
            source_loc,
            solver_dt=solver_dt,
            snapshot_stride=1,
            wavefield_stride=1,
            station_stride=0,
            nsteps=nsteps,
        )
        output_dir = work_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        _run_cmd(
            [
                str(solver_bin),
                "--config",
                str(config_path),
                "--partitions-dir",
                str(part_dir),
                "--output-dir",
                str(output_dir),
            ]
        )
        verify_res = _run_cmd(
            [str(verifier), "--run-dir", str(work_dir), "--cutoff-step", str(cutoff_step)]
        )
        print(verify_res.stdout.strip())
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_group_4b(build_dir: Path) -> bool:
    """Group 4B: Viscoelastic SLS material-point branch energy and dissipation."""
    verifier = _require_file(
        build_dir / "tests/test_visco_energy", "build with: bash scripts/build.sh --debug --fp64"
    )
    verify_res = _run_cmd([str(verifier), "--verify-4b"])
    print(verify_res.stdout.strip())
    return True


def run_group_4c(build_dir: Path, bin_dir: Path) -> bool:
    """Group 4C: Viscoelastic 3D periodic standing waves & production --resume cross-check."""
    for shear_quality, bulk_quality in ((25.0, 35.0), (20.0, 30.0), (200.0, 300.0)):
        print(f"Group 4C Q_mu={shear_quality} Q_kappa={bulk_quality}", flush=True)
        _standing_wave_checkpoint(build_dir, bin_dir, shear_quality, bulk_quality)
    return True


def _standing_wave_checkpoint(
    build_dir: Path, bin_dir: Path, q_mu_val: float, q_kappa_val: float
) -> None:
    verifier = _require_file(
        build_dir / "tests/test_visco_energy", "build with: bash scripts/build.sh --debug --fp64"
    )
    solver_bin = _require_file(
        bin_dir / "sem_solver_viscoelastic_mpi", "build with: bash scripts/build.sh --fp64"
    )

    polynomial_order = 4
    ngll = polynomial_order + 1
    nx_elements, ny_elements, nz_elements = 4, 2, 2
    cell_size_m = 250.0
    lx_m = nx_elements * cell_size_m
    ly_m = ny_elements * cell_size_m
    lz_m = nz_elements * cell_size_m
    density_kg_m3 = 2500.0
    vp_ref_m_s = 4000.0
    vs_ref_m_s = 2300.0
    reference_hz = 2.0
    solver_dt = 0.0005
    duration_s = 0.5
    n_intervals = round(duration_s / solver_dt)  # 1000
    nsteps = n_intervals + 2  # step 1 -> 1001
    compare_step = 1 + n_intervals

    work_dir = _make_tmp_dir("group4c_visco_")
    try:
        mesh = create_rectilinear_hex_mesh(
            np.linspace(0.0, lx_m, nx_elements + 1),
            np.linspace(0.0, ly_m, ny_elements + 1),
            np.linspace(0.0, lz_m, nz_elements + 1),
        )
        topo_dict = extract_topology(mesh)
        topology = TopologyData(
            n_vertex=topo_dict["vertex_to_coord"].shape[0],
            n_edge=topo_dict["edge_to_vertex"].shape[0],
            n_surface=topo_dict["surface_to_edge"].shape[0],
            n_cell=topo_dict["cell_to_surface"].shape[0],
            vertex_to_coord=topo_dict["vertex_to_coord"],
            edge_to_vertex=topo_dict["edge_to_vertex"],
            surface_to_edge=topo_dict["surface_to_edge"],
            cell_to_surface=topo_dict["cell_to_surface"],
        )
        coords, jacobian, dxi_dx, geom_mass = compute_gll_geometry(topology, polynomial_order)
        n_cells = topology.n_cell
        shape = (n_cells, ngll, ngll, ngll)

        iz_grid, iy_grid, ix_grid = np.meshgrid(
            np.arange(nz_elements), np.arange(ny_elements), np.arange(nx_elements), indexing="ij"
        )
        cell_ix, cell_iy, cell_iz = ix_grid.ravel(), iy_grid.ravel(), iz_grid.ravel()
        gll_i, gll_j, gll_k = np.meshgrid(
            np.arange(ngll), np.arange(ngll), np.arange(ngll), indexing="ij"
        )
        nx_nodes = nx_elements * polynomial_order
        ny_nodes = ny_elements * polynomial_order
        nz_nodes = nz_elements * polynomial_order
        global_ix = (cell_ix[:, None, None, None] * polynomial_order + gll_i[None, ...]) % nx_nodes
        global_iy = (cell_iy[:, None, None, None] * polynomial_order + gll_j[None, ...]) % ny_nodes
        global_iz = (cell_iz[:, None, None, None] * polynomial_order + gll_k[None, ...]) % nz_nodes
        node_ids = ((global_iz * ny_nodes + global_iy) * nx_nodes + global_ix).astype(np.int32)
        n_unique_nodes = nx_nodes * ny_nodes * nz_nodes
        unique_coords = np.empty((n_unique_nodes, 3), dtype=np.float64)
        unique_coords[node_ids.ravel()] = coords.reshape(-1, 3)

        q_mu_arr = np.full(shape, q_mu_val, dtype=np.float64)
        q_kappa_arr = np.full(shape, q_kappa_val, dtype=np.float64)
        tau_sigma, tau_epsilon_mu = compute_tau_from_q(q_mu_arr, ngll, n_sls=3, f0=reference_hz)
        tau_sigma_kappa, tau_epsilon_kappa = compute_tau_from_q(
            q_kappa_arr, ngll, n_sls=3, f0=reference_hz
        )
        if not np.array_equal(tau_sigma, tau_sigma_kappa):
            raise RuntimeError("Inconsistent tau_sigma between Q_mu and Q_kappa")
        mu_ref = density_kg_m3 * vs_ref_m_s**2
        kappa_ref = density_kg_m3 * (vp_ref_m_s**2 - 4.0 * vs_ref_m_s**2 / 3.0)
        mu_unrelaxed = mu_ref * compute_unrelaxed_modulus_scale(
            tau_sigma, tau_epsilon_mu, reference_hz
        )
        kappa_unrelaxed = kappa_ref * compute_unrelaxed_modulus_scale(
            tau_sigma, tau_epsilon_kappa, reference_hz
        )
        lambda_unrelaxed = kappa_unrelaxed - 2.0 * mu_unrelaxed / 3.0

        part_dir = work_dir / "partitions"
        part_dir.mkdir(parents=True, exist_ok=True)
        with h5py.File(part_dir / "partition_0.h5", "w") as part_file:
            part_group = part_file.create_group("partition")
            part_group.attrs["n_ranks"] = 1
            part_group.create_dataset(
                "local_cell_ids", data=np.arange(n_cells, dtype=np.int64), compression=None
            )
            part_group.create_group("exchange")
            cell_group = part_file.create_group("field/cell")
            cell_group.attrs["n_rank_node"] = n_unique_nodes
            cell_group.create_dataset("coords", data=coords, compression=None)
            cell_group.create_dataset("dxi_dx", data=dxi_dx, compression=None)
            cell_group.create_dataset("jacobian", data=jacobian, compression=None)
            cell_group.create_dataset("mass", data=geom_mass * density_kg_m3, compression=None)
            cell_group.create_dataset(
                "vp", data=np.full(shape, vp_ref_m_s, dtype=np.float64), compression=None
            )
            cell_group.create_dataset(
                "vs", data=np.full(shape, vs_ref_m_s, dtype=np.float64), compression=None
            )
            cell_group.create_dataset(
                "density", data=np.full(shape, density_kg_m3, dtype=np.float64), compression=None
            )
            cell_group.create_dataset("mu", data=mu_unrelaxed, compression=None)
            cell_group.create_dataset("lambda", data=lambda_unrelaxed, compression=None)
            cell_group.create_dataset(
                "damping", data=np.zeros(shape, dtype=np.float64), compression=None
            )
            cell_group.create_dataset(
                "is_pml", data=np.zeros(n_cells, dtype=np.int8), compression=None
            )
            cell_group.create_dataset(
                "local_cell2global_node", data=node_ids.ravel(), compression=None
            )
            cell_group.create_dataset(
                "local_cell2rank_node", data=node_ids.ravel(), compression=None
            )
            tau_sigma_dset = cell_group.create_dataset(
                "tau_sigma", data=tau_sigma, compression=None
            )
            tau_sigma_dset.attrs["n_sls"] = 3
            tau_sigma_dset.attrs["f0_Hz"] = reference_hz
            cell_group.create_dataset("tau_epsilon_mu", data=tau_epsilon_mu, compression=None)
            cell_group.create_dataset(
                "tau_epsilon_kappa", data=tau_epsilon_kappa, compression=None
            )

        _write_zero_source_config(
            work_dir / "config.h5",
            title="group4c_visco_periodic",
            polynomial_order=polynomial_order,
            nx_elements=nx_elements,
            ny_elements=ny_elements,
            nz_elements=nz_elements,
            domain_bounds=(0.0, lx_m, 0.0, ly_m, 0.0, lz_m),
            solver_dt=solver_dt,
            nsteps=nsteps,
            snapshot_stride=compare_step,
            wavefield_fields="displacement,velocity,acceleration",
            wavefield_enabled=False,
            restart_dt_s=solver_dt * compare_step,
        )

        total_local_nodes = n_cells * (ngll**3)
        for wave_component in (0, 1):
            init_dir = work_dir / "init_state"
            output_dir = work_dir / "output"
            if init_dir.exists():
                shutil.rmtree(init_dir)
            if output_dir.exists():
                shutil.rmtree(output_dir)
            init_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)

            init_velocity = np.zeros((n_unique_nodes, 3), dtype=np.float64)
            init_velocity[:, wave_component] = 1.0e-3 * np.sin(
                2.0 * np.pi * unique_coords[:, 0] / lx_m
            )
            with h5py.File(init_dir / "restart_0.h5", "w") as restart_file:
                restart_file.attrs.update(
                    rank=0,
                    ngll=ngll,
                    use_global_dof=1,
                    n_rank_node=n_unique_nodes,
                    step=1,
                    time_s=0.0,
                )
                restart_file.create_dataset(
                    "displacement", data=np.zeros(n_unique_nodes * 3), compression=None
                )
                restart_file.create_dataset(
                    "velocity", data=init_velocity.ravel(), compression=None
                )
                restart_file.create_dataset(
                    "acceleration", data=np.zeros(n_unique_nodes * 3), compression=None
                )
                restart_file.create_dataset(
                    "pml_damping", data=np.zeros(n_unique_nodes), compression=None
                )
                restart_file.create_dataset(
                    "rmemory_sls", data=np.zeros(total_local_nodes * 3 * 6), compression=None
                )
                restart_file.create_dataset(
                    "sls_strain_old", data=np.zeros(total_local_nodes * 6), compression=None
                )
            shutil.copy2(init_dir / "restart_0.h5", output_dir / "restart_0.h5")

            _run_cmd([str(solver_bin), "--output-dir", "output", "--resume"], cwd=work_dir)
            assert set(output_dir.glob("*.h5")) == {output_dir / "restart_0.h5"}
            verify_res = _run_cmd(
                [
                    str(verifier),
                    "--verify-4c",
                    str(work_dir),
                    "--component",
                    str(wave_component),
                    "--length",
                    str(lx_m),
                    "--dt-coarse",
                    "0.001",
                    "--dt-fine",
                    str(solver_dt),
                    "--duration",
                    str(duration_s),
                    "--compare-step",
                    str(compare_step),
                ]
            )
            print(verify_res.stdout.strip())
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_group_6(build_dir: Path, bin_dir: Path) -> bool:
    """Group 6: Order-5 variable-coefficient MMS + preprocess sampling + --resume cross-check."""
    verifier = _require_file(
        build_dir / "tests/test_mms_variable_elastic",
        "build with: bash scripts/build.sh --debug --fp64",
    )
    solver_bin = _require_file(
        bin_dir / "sem_solver_elastic_mpi", "build with: bash scripts/build.sh --fp64"
    )

    domain_length_m = 1000.0
    elements_per_axis = 4
    polynomial_order = 5
    ngll = polynomial_order + 1
    density_base = 2500.0
    vp_base = 4000.0
    vs_base = 2300.0
    mu_base = density_base * vs_base**2
    lambda_base = density_base * (vp_base**2 - 2.0 * vs_base**2)
    solver_dt = 0.00025

    work_dir = _make_tmp_dir("group6_mms_")
    try:
        edges = np.linspace(0.0, domain_length_m, elements_per_axis + 1)
        mesh = create_rectilinear_hex_mesh(edges, edges, edges)
        topo_dict = extract_topology(mesh)
        topology = TopologyData(
            n_vertex=topo_dict["vertex_to_coord"].shape[0],
            n_edge=topo_dict["edge_to_vertex"].shape[0],
            n_surface=topo_dict["surface_to_edge"].shape[0],
            n_cell=topo_dict["cell_to_surface"].shape[0],
            vertex_to_coord=topo_dict["vertex_to_coord"],
            edge_to_vertex=topo_dict["edge_to_vertex"],
            surface_to_edge=topo_dict["surface_to_edge"],
            cell_to_surface=topo_dict["cell_to_surface"],
        )
        coords, jacobian, dxi_dx, geom_mass = compute_gll_geometry(topology, polynomial_order)

        def density_fn(coord_x, _coord_y, _coord_z):
            return density_base * (1.0 + 0.1 * (coord_x / domain_length_m))

        def lambda_fn(_coord_x, coord_y, _coord_z):
            return lambda_base * (1.0 + 0.2 * (coord_y / domain_length_m))

        def mu_fn(_coord_x, _coord_y, coord_z):
            return mu_base * (1.0 + 0.15 * (coord_z / domain_length_m))

        def vp_fn(coord_x, coord_y, coord_z):
            rho_val = density_fn(coord_x, coord_y, coord_z)
            lam_val = lambda_fn(coord_x, coord_y, coord_z)
            mu_val = mu_fn(coord_x, coord_y, coord_z)
            return np.sqrt((lam_val + 2.0 * mu_val) / rho_val)

        def vs_fn(coord_x, coord_y, coord_z):
            rho_val = density_fn(coord_x, coord_y, coord_z)
            mu_val = mu_fn(coord_x, coord_y, coord_z)
            return np.sqrt(mu_val / rho_val)

        sampled_vp, sampled_vs, sampled_rho = load_and_interpolate(
            None, coords, vp_func=vp_fn, vs_func=vs_fn, density_func=density_fn
        )
        exact_rho = density_fn(coords[..., 0], coords[..., 1], coords[..., 2])
        exact_lambda = lambda_fn(coords[..., 0], coords[..., 1], coords[..., 2])
        exact_mu = mu_fn(coords[..., 0], coords[..., 1], coords[..., 2])
        exact_vp = np.sqrt((exact_lambda + 2.0 * exact_mu) / exact_rho)
        exact_vs = np.sqrt(exact_mu / exact_rho)
        max_vp_err = float(np.max(np.abs(sampled_vp - exact_vp) / exact_vp))
        max_vs_err = float(np.max(np.abs(sampled_vs - exact_vs) / exact_vs))
        max_rho_err = float(np.max(np.abs(sampled_rho - exact_rho) / exact_rho))
        if max(max_vp_err, max_vs_err, max_rho_err) > 1.0e-14:
            raise RuntimeError(
                f"Material sampling mismatch: vp={max_vp_err}, vs={max_vs_err}, rho={max_rho_err}"
            )

        iz_grid, iy_grid, ix_grid = np.meshgrid(
            np.arange(elements_per_axis),
            np.arange(elements_per_axis),
            np.arange(elements_per_axis),
            indexing="ij",
        )
        cell_ix, cell_iy, cell_iz = ix_grid.ravel(), iy_grid.ravel(), iz_grid.ravel()
        gll_i, gll_j, gll_k = np.meshgrid(
            np.arange(ngll), np.arange(ngll), np.arange(ngll), indexing="ij"
        )
        nodes_per_axis = elements_per_axis * polynomial_order + 1
        global_ix = cell_ix[:, None, None, None] * polynomial_order + gll_i[None, ...]
        global_iy = cell_iy[:, None, None, None] * polynomial_order + gll_j[None, ...]
        global_iz = cell_iz[:, None, None, None] * polynomial_order + gll_k[None, ...]
        node_ids = ((global_iz * nodes_per_axis + global_iy) * nodes_per_axis + global_ix).astype(
            np.int32
        )
        n_unique_nodes = nodes_per_axis**3
        n_cells = topology.n_cell

        part_dir = work_dir / "partitions"
        part_dir.mkdir(parents=True, exist_ok=True)
        with h5py.File(part_dir / "partition_0.h5", "w") as part_file:
            part_group = part_file.create_group("partition")
            part_group.attrs["n_ranks"] = 1
            part_group.create_dataset(
                "local_cell_ids", data=np.arange(n_cells, dtype=np.int64), compression=None
            )
            part_group.create_group("exchange")
            cell_group = part_file.create_group("field/cell")
            cell_group.attrs["n_rank_node"] = n_unique_nodes
            cell_group.create_dataset("coords", data=coords, compression=None)
            cell_group.create_dataset("dxi_dx", data=dxi_dx, compression=None)
            cell_group.create_dataset("jacobian", data=jacobian, compression=None)
            cell_group.create_dataset("mass", data=geom_mass * exact_rho, compression=None)
            cell_group.create_dataset("vp", data=exact_vp, compression=None)
            cell_group.create_dataset("vs", data=exact_vs, compression=None)
            cell_group.create_dataset("density", data=exact_rho, compression=None)
            cell_group.create_dataset("mu", data=exact_mu, compression=None)
            cell_group.create_dataset("lambda", data=exact_lambda, compression=None)
            cell_group.create_dataset(
                "damping",
                data=np.zeros((n_cells, ngll, ngll, ngll), dtype=np.float64),
                compression=None,
            )
            cell_group.create_dataset(
                "is_pml", data=np.zeros(n_cells, dtype=np.int8), compression=None
            )
            cell_group.create_dataset(
                "local_cell2global_node", data=node_ids.ravel(), compression=None
            )
            cell_group.create_dataset(
                "local_cell2rank_node", data=node_ids.ravel(), compression=None
            )

        _write_zero_source_config(
            work_dir / "config_0125.h5",
            title="group6_mms_0125",
            polynomial_order=polynomial_order,
            nx_elements=elements_per_axis,
            ny_elements=elements_per_axis,
            nz_elements=elements_per_axis,
            domain_bounds=(0.0, domain_length_m, 0.0, domain_length_m, 0.0, domain_length_m),
            solver_dt=solver_dt,
            nsteps=502,
            snapshot_stride=501,
            wavefield_fields="displacement,velocity,acceleration,stress",
        )
        _write_zero_source_config(
            work_dir / "config_0500.h5",
            title="group6_mms_0500",
            polynomial_order=polynomial_order,
            nx_elements=elements_per_axis,
            ny_elements=elements_per_axis,
            nz_elements=elements_per_axis,
            domain_bounds=(0.0, domain_length_m, 0.0, domain_length_m, 0.0, domain_length_m),
            solver_dt=solver_dt,
            nsteps=2002,
            snapshot_stride=2001,
            wavefield_fields="displacement,velocity,acceleration,stress",
        )

        (work_dir / "output").mkdir(parents=True, exist_ok=True)
        _run_cmd([str(verifier), "--write-init-dir", str(work_dir)])
        init_restart_backup = work_dir / "init_restart_0.h5"
        shutil.copy2(work_dir / "output/restart_0.h5", init_restart_backup)

        for cfg_name in ("config_0125.h5", "config_0500.h5"):
            shutil.copy2(init_restart_backup, work_dir / "output/restart_0.h5")
            _run_cmd(
                [str(solver_bin), "--config", cfg_name, "--output-dir", "output", "--resume"],
                cwd=work_dir,
            )

        verify_res = _run_cmd([str(verifier), "--verify-mms", "--cross-check-dir", str(work_dir)])
        print(
            f"  preprocess load_and_interpolate max_rel_diff: "
            f"vp={max_vp_err:.3e} vs={max_vs_err:.3e} rho={max_rho_err:.3e}"
        )
        print(verify_res.stdout.strip())
        return True
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _run_python_script(script_path: Path, args: list[str], bin_dir: Path) -> bool:
    env = os.environ.copy()
    env["SEM_BIN_DIR"] = str(bin_dir)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    subprocess.run([sys.executable, str(script_path), *args], env=env, check=True)
    return True


def _parse_groups(raw_value: str) -> list[str]:
    if raw_value == "all":
        return list(GROUP_ORDER)
    requested = [item.strip().lower() for item in raw_value.split(",") if item.strip()]
    invalid = [item for item in requested if item not in GROUP_ORDER]
    if invalid:
        raise ValueError(f"Unknown group(s): {invalid}; valid: all, {', '.join(GROUP_ORDER)}")
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        default="all",
        help="Comma-separated group list or 'all' (valid: 1,2,3,4a,4b,4c,5,6,7)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=PROJECT_ROOT / "build-debug-fp64",
        help="FP64 Debug CMake build directory containing tests/",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=Path(os.environ.get("SEM_BIN_DIR", PROJECT_ROOT / "bin-fp64")),
        help="FP64 binary directory containing sem_solver_*_mpi",
    )
    parser.add_argument("--ranks", type=int, default=8, help="MPI rank count for Group 5")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check module imports and delegate script syntax without running solvers",
    )
    args = parser.parse_args()

    groups = _parse_groups(args.group)
    if args.check:
        for script_rel in (
            "examples/verification/reciprocity/run.py",
            "examples/verification/surface-lamb/run.py",
            "examples/verification/layered-surface-waves/run.py",
        ):
            subprocess.run(
                [sys.executable, "-m", "py_compile", str(PROJECT_ROOT / script_rel)], check=True
            )
        print(f"seven_group_suite check OK (groups: {', '.join(groups)})")
        return 0

    all_passed = True
    for group_name in groups:
        if group_name == "1":
            passed = run_group_1(args.build_dir)
        elif group_name == "2":
            passed = run_group_2(args.build_dir, args.bin_dir)
        elif group_name == "3":
            passed = _run_python_script(
                PROJECT_ROOT / "examples/verification/reciprocity/run.py",
                ["--ranks", "1", "2"],
                args.bin_dir,
            )
        elif group_name == "4a":
            passed = run_group_4a(args.build_dir, args.bin_dir)
        elif group_name == "4b":
            passed = run_group_4b(args.build_dir)
        elif group_name == "4c":
            passed = run_group_4c(args.build_dir, args.bin_dir)
        elif group_name == "5":
            passed = _run_python_script(
                PROJECT_ROOT / "examples/verification/surface-lamb/run.py",
                ["--ranks", str(args.ranks)],
                args.bin_dir,
            )
        elif group_name == "6":
            passed = run_group_6(args.build_dir, args.bin_dir)
        elif group_name == "7":
            passed = _run_python_script(
                PROJECT_ROOT / "examples/verification/layered-surface-waves/run.py",
                [],
                args.bin_dir,
            )
        else:
            raise ValueError(f"Unhandled group: {group_name}")
        all_passed = all_passed and passed

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
