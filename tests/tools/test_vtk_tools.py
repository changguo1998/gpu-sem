"""End-to-end tests for C++ VTK converters (model, partition, wavefield, wavefield_detail)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from examples.halfspace.mesh_gen import create_regular_hex_mesh
from tools.gmsh_to_hdf5 import extract_topology, write_topology

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_bin_dir() -> Path:
    configured = os.environ.get("SEM_BIN_DIR")
    if configured:
        return Path(configured)
    debug_dir = PROJECT_ROOT / "bin-debug"
    return debug_dir if debug_dir.is_dir() else PROJECT_ROOT / "bin"


def _parse_legacy_vtk(path: Path) -> dict:
    """Parse big-endian legacy VTK 3.0 binary unstructured grid."""
    raw = path.read_bytes()
    pos = 0

    def next_line() -> str:
        nonlocal pos
        end = raw.index(b"\n", pos)
        line = raw[pos:end].decode("ascii")
        pos = end + 1
        return line

    header = [next_line() for _ in range(4)]
    assert header[0].startswith("# vtk DataFile Version 3.0")
    result: dict = {"points": None, "n_cells": 0, "cell_data": {}, "point_data": {}}
    section = None
    while pos < len(raw):
        line = next_line()
        if not line.strip():
            continue
        parts = line.split()
        key = parts[0]
        if key == "POINTS":
            n_pts = int(parts[1])
            arr = np.frombuffer(raw, dtype=">f4", count=n_pts * 3, offset=pos).reshape(n_pts, 3)
            pos += n_pts * 3 * 4
            result["points"] = arr.astype(np.float32)
        elif key == "CELLS":
            n_cells, total_ints = int(parts[1]), int(parts[2])
            result["n_cells"] = n_cells
            pos += total_ints * 4
        elif key == "CELL_TYPES":
            n_cells = int(parts[1])
            pos += n_cells * 4
        elif key == "CELL_DATA":
            section = ("cell_data", int(parts[1]))
        elif key == "POINT_DATA":
            section = ("point_data", int(parts[1]))
        elif key == "SCALARS" and section is not None:
            name = parts[1]
            lookup = next_line()
            assert lookup.startswith("LOOKUP_TABLE")
            sec_name, count = section
            arr = np.frombuffer(raw, dtype=">f4", count=count, offset=pos).astype(np.float32)
            pos += count * 4
            result[sec_name][name] = arr
        elif key == "VECTORS" and section is not None:
            name = parts[1]
            sec_name, count = section
            arr = (
                np.frombuffer(raw, dtype=">f4", count=count * 3, offset=pos)
                .reshape(count, 3)
                .astype(np.float32)
            )
            pos += count * 3 * 4
            result[sec_name][name] = arr
        else:
            raise AssertionError(f"Unexpected VTK line: {line!r}")
    return result


def test_all_four_vtk_tools_end_to_end(tmp_path: Path) -> None:
    """Verify model2vtk, partition2vtk, wavefield2vtk, wavefield2vtk_detail on N=2, 2-rank run."""
    bin_dir = _resolve_bin_dir()
    tools = {
        name: bin_dir / f"sem_{name}"
        for name in ("model2vtk", "partition2vtk", "wavefield2vtk", "wavefield2vtk_detail")
    }
    solver = bin_dir / "sem_solver_elastic_mpi"
    mpirun = shutil.which("mpirun")
    if not solver.is_file() or mpirun is None or not all(p.is_file() for p in tools.values()):
        pytest.skip("VTK tools, MPI solver, or mpirun unavailable")

    mesh = create_regular_hex_mesh(4, 4, 4, 4000.0, 4000.0, 4000.0)
    write_topology(str(tmp_path / "model.h5"), extract_topology(mesh))
    (tmp_path / "config.py").write_text(
        """
import numpy as np
title = "vtk_test"
nx_elements = 4
ny_elements = 4
nz_elements = 4
polynomial_order = 2
total_duration_s = 0.2
cfl_safety = 0.35
log_stride = 100
restart_dt_s = 0.0
storage_limit_gb = 2.0
n_ranks = 2
pml_thickness = {"xmin": 1, "xmax": 1, "ymin": 1, "ymax": 1, "zmin": 1, "zmax": 1}
source_x_m = 1500.0
source_y_m = 1500.0
source_z_m = 1500.0
source_force_vector = [0.6, 0.3, 0.7]
f0_for_pml_hz = 2.0
wavefield_output = {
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
    "dt_s": 0.1,
    "precision": "float32",
    "include_pml": False,
}
def stf_func(time_s):
    phase = np.pi * 2.5 * (time_s - 0.08)
    return 1.0e14 * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))
def vp_m_s(x, y, z): return 4000.0
def vs_m_s(x, y, z): return 2300.0
def density_kg_m3(x, y, z): return 2600.0
""".lstrip(),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    subprocess.run([sys.executable, "-m", "preprocess"], cwd=tmp_path, env=env, check=True)
    subprocess.run(
        [mpirun, "-n", "2", str(solver), "--output-dir", "output"], cwd=tmp_path, check=True
    )

    vtk_dir = tmp_path / "vtk"
    # 1. model2vtk (with --config and verifies 0-based source cell index)
    subprocess.run(
        [
            str(tools["model2vtk"]),
            "--model",
            str(tmp_path / "model.h5"),
            "--config",
            str(tmp_path / "config.h5"),
            "--vtk-dir",
            str(vtk_dir),
        ],
        cwd=tmp_path,
        check=True,
    )
    model_vtk = _parse_legacy_vtk(vtk_dir / "model.vtk")
    with h5py.File(tmp_path / "model.h5", "r") as mf:
        n_vertices = int(mf["topology"].attrs["n_vertex"])
    with h5py.File(tmp_path / "config.h5", "r") as cf:
        src_cell = int(cf["source/cells/cell_ids"][0])
    # Mesh vertices come first, then GLL points (27 per cell for N=2).
    gll_src_slice = slice(n_vertices + src_cell * 27, n_vertices + (src_cell + 1) * 27)
    assert np.max(model_vtk["point_data"]["Source_Coeff"][gll_src_slice]) > 0.0

    # 2. partition2vtk (with --partitions-dir + rejects unknown option)
    bad = subprocess.run([str(tools["partition2vtk"]), "--bogus"], capture_output=True, text=True)
    assert bad.returncode != 0
    subprocess.run(
        [
            str(tools["partition2vtk"]),
            "--model",
            str(tmp_path / "model.h5"),
            "--partitions-dir",
            str(tmp_path / "partitions"),
            "--vtk-dir",
            str(vtk_dir),
        ],
        cwd=tmp_path,
        check=True,
    )
    p0 = _parse_legacy_vtk(vtk_dir / "partition_0.vtk")
    p1 = _parse_legacy_vtk(vtk_dir / "partition_1.vtk")
    assert p0["n_cells"] + p1["n_cells"] == 64

    # Find last recorded step
    steps = sorted(
        {int(p.stem.split("_")[2]) for p in (tmp_path / "output").glob("record_*_*.h5")}
    )
    last_step = steps[-1]

    # 3. wavefield2vtk (cell-averaged, exact match without 6x factor)
    subprocess.run(
        [
            str(tools["wavefield2vtk"]),
            "--model",
            str(tmp_path / "model.h5"),
            "--input-dir",
            str(tmp_path / "output"),
            "--vtk-dir",
            str(vtk_dir),
            "--step",
            str(last_step),
        ],
        cwd=tmp_path,
        check=True,
    )
    wf_vtk = _parse_legacy_vtk(vtk_dir / f"wavefield_{last_step}.vtk")
    assert wf_vtk["n_cells"] == 64
    assert np.sum(wf_vtk["cell_data"]["recorded_flag"]) == 8.0

    # 4. wavefield2vtk_detail (unmerged GLL sub-hexes, works for N=2 != 5)
    subprocess.run(
        [
            str(tools["wavefield2vtk_detail"]),
            "--model",
            str(tmp_path / "model.h5"),
            "--input-dir",
            str(tmp_path / "output"),
            "--vtk-dir",
            str(vtk_dir),
            "--step",
            str(last_step),
        ],
        cwd=tmp_path,
        check=True,
    )
    detail_vtk = _parse_legacy_vtk(vtk_dir / f"wavefield_detail_{last_step}.vtk")
    assert detail_vtk["points"].shape == (8 * 27, 3)
    assert detail_vtk["n_cells"] == 8 * 8

    # Compare exact numeric values against record files
    offset = 0
    for rank in (0, 1):
        with h5py.File(tmp_path / "output" / f"wavefield_map_{rank}.h5", "r") as mf:
            n_out = int(mf.attrs["n_output_cell"])
            if n_out == 0:
                continue
            gids = np.asarray(mf["output_cell_global_ids"])
            cell2node = np.asarray(mf["output_cell2output_node"], dtype=np.int64)
        with h5py.File(tmp_path / "output" / f"record_{rank}_{last_step}.h5", "r") as rf:
            disp_nodal = np.asarray(rf["displacement"][0], dtype=np.float32)
            disp_local = disp_nodal[cell2node]
            strain = np.asarray(rf["strain"][0], dtype=np.float32)
            stress = np.asarray(rf["stress"][0], dtype=np.float32)
            rotation = np.asarray(rf["rotation"][0], dtype=np.float32)
            divergence = np.asarray(rf["divergence"][0, ..., 0], dtype=np.float32)
            pressure = np.asarray(rf["pressure"][0, ..., 0], dtype=np.float32)
        for local_idx, gid in enumerate(gids):
            np.testing.assert_allclose(
                wf_vtk["cell_data"]["displacement"][gid],
                disp_local[local_idx].astype(np.float64).mean(axis=0),
                rtol=1e-5,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                wf_vtk["cell_data"]["strain_xx"][gid],
                strain[local_idx, :, 0].astype(np.float64).mean(),
                rtol=1e-5,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                wf_vtk["cell_data"]["stress_yy"][gid],
                stress[local_idx, :, 1].astype(np.float64).mean(),
                rtol=1e-5,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                wf_vtk["cell_data"]["rotation"][gid],
                rotation[local_idx].astype(np.float64).mean(axis=0),
                rtol=1e-5,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                wf_vtk["cell_data"]["divergence"][gid],
                divergence[local_idx].astype(np.float64).mean(),
                rtol=1e-5,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                wf_vtk["cell_data"]["pressure"][gid],
                pressure[local_idx].astype(np.float64).mean(),
                rtol=1e-5,
                atol=1e-10,
            )
        n_pts = n_out * 27
        np.testing.assert_allclose(
            detail_vtk["point_data"]["displacement"][offset : offset + n_pts],
            disp_local.reshape(-1, 3),
            rtol=1e-6,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            detail_vtk["point_data"]["strain_zz"][offset : offset + n_pts],
            strain[..., 2].reshape(-1),
            rtol=1e-6,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            detail_vtk["point_data"]["stress_xz"][offset : offset + n_pts],
            stress[..., 4].reshape(-1),
            rtol=1e-6,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            detail_vtk["point_data"]["rotation"][offset : offset + n_pts],
            rotation.reshape(-1, 3),
            rtol=1e-6,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            detail_vtk["point_data"]["divergence"][offset : offset + n_pts],
            divergence.reshape(-1),
            rtol=1e-6,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            detail_vtk["point_data"]["pressure"][offset : offset + n_pts],
            pressure.reshape(-1),
            rtol=1e-6,
            atol=1e-10,
        )
        offset += n_pts
