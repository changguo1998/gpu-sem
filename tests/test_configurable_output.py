"""End-to-end tests for Stage 2 configurable 3D force, wavefield output, and stations."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_bin_dir() -> Path:
    configured = os.environ.get("GF_BIN_DIR")
    if configured:
        return Path(configured)
    debug_dir = PROJECT_ROOT / "bin-debug"
    return debug_dir if debug_dir.is_dir() else PROJECT_ROOT / "bin"


def _cuda_gpu_available() -> bool:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    done = subprocess.run([nvidia_smi, "-L"], check=False, capture_output=True, text=True)
    return done.returncode == 0 and "GPU " in done.stdout


def _run_preprocess(case_dir: Path, config_text: str, nx: int, ny: int, nz: int, dims: tuple):
    case_dir.mkdir(parents=True, exist_ok=True)
    mesh = create_regular_hex_mesh(nx, ny, nz, dims[0], dims[1], dims[2])
    write_topology(str(case_dir / "model.h5"), extract_topology(mesh))
    (case_dir / "config.py").write_text(config_text.lstrip(), encoding="utf-8")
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


def _run_solver(case_dir: Path, backend: str = "mpi", n_ranks: int = 2):
    bin_dir = _resolve_bin_dir()
    solver = bin_dir / f"gf_solver_elastic_{backend}"
    if not solver.is_file():
        pytest.skip(f"solver not built: {solver}")
    if backend == "cuda" and not _cuda_gpu_available():
        pytest.skip("CUDA GPU unavailable")
    cmd = []
    if backend == "mpi":
        mpirun = shutil.which("mpirun")
        if mpirun is None:
            pytest.skip("mpirun unavailable")
        cmd.extend([mpirun, "-n", str(n_ranks)])
    cmd.extend([str(solver), "--output-dir", "output"])
    subprocess.run(cmd, cwd=case_dir, check=True, capture_output=True, text=True)


def _make_config(
    *,
    force_vector: list[float],
    wavefield_output: str,
    station_output: str,
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
    n_ranks: int = 2,
    pml: dict[str, int] | None = None,
    layered_z: float | None = None,
) -> str:
    if pml is None:
        pml = {"xmin": 0, "xmax": 0, "ymin": 0, "ymax": 0, "zmin": 0, "zmax": 0}
    ix = nx - pml["xmin"] - pml["xmax"]
    iy = ny - pml["ymin"] - pml["ymax"]
    if layered_z is None:
        mat_code = """
def vp_m_s(x, y, z): return 4000.0
def vs_m_s(x, y, z): return 2300.0
def density_kg_m3(x, y, z): return 2600.0
"""
    else:
        mat_code = f"""
def vp_m_s(x, y, z): return np.where(z <= {layered_z}, 2500.0, 5000.0)
def vs_m_s(x, y, z): return np.where(z <= {layered_z}, 1400.0, 3000.0)
def density_kg_m3(x, y, z): return np.where(z <= {layered_z}, 2100.0, 2700.0)
"""
    return f"""
import numpy as np
title = "configurable_io_test"
nx_elements = {nx}
ny_elements = {ny}
nz_elements = {nz}
polynomial_order = 2
total_duration_s = 0.30
cfl_safety = 0.35
log_stride = 100
restart_dt_s = 0.0
storage_limit_gb = 2.0
record_depth_max_m = 4000.0
tilex_elements = [{ix}]
tiley_elements = [{iy}]
n_ranks = {n_ranks}
pml_thickness = {pml!r}
source_x_m = 1750.0
source_y_m = 1750.0
source_z_m = 1750.0
source_force_vector = {force_vector!r}
f0_for_pml_hz = 2.0
wavefield_output = {wavefield_output}
station_output = {station_output}
def stf_func(time_s):
    phase = np.pi * 2.5 * (time_s - 0.12)
    return 1.0e14 * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))
{mat_code}
"""


def test_oblique_3d_force_vector_superposition(tmp_path: Path) -> None:
    """Linear elasticity implies F=[0.6,0.3,0.7] matches sum of basis force runs."""
    wf = '{"enabled": False}'
    st = """{
        "enabled": True,
        "fields": ["displacement", "velocity", "acceleration", "strain"],
        "dt_s": 0.05,
        "precision": "float64",
        "stations": [{"name": "S1", "x_m": 2500.0, "y_m": 2250.0, "z_m": 2250.0}],
    }"""
    responses = {}
    for label, fvec in (
        ("x", [1.0, 0.0, 0.0]),
        ("y", [0.0, 1.0, 0.0]),
        ("z", [0.0, 0.0, 1.0]),
        ("mix", [0.6, 0.3, 0.7]),
    ):
        case_dir = tmp_path / label
        _run_preprocess(
            case_dir,
            _make_config(force_vector=fvec, wavefield_output=wf, station_output=st, n_ranks=1),
            4,
            4,
            4,
            (4000.0, 4000.0, 4000.0),
        )
        _run_solver(case_dir, backend="mpi", n_ranks=1)
        assert not list((case_dir / "output").glob("record_*_*.h5"))
        assert not list((case_dir / "output").glob("wavefield_map_*.h5"))
        with h5py.File(case_dir / "output" / "stations.h5", "r") as sf:
            responses[label] = {
                name: np.asarray(sf[name], dtype=np.float64)
                for name in ("displacement", "velocity", "acceleration", "strain")
            }

    for name in ("displacement", "velocity", "acceleration", "strain"):
        expected = (
            0.6 * responses["x"][name] + 0.3 * responses["y"][name] + 0.7 * responses["z"][name]
        )
        actual = responses["mix"][name]
        rel = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        assert rel < 1.0e-4, f"{name} superposition rel_l2={rel:.3e}"


def test_station_matches_wavefield_at_gll_node_and_include_pml(tmp_path: Path) -> None:
    """include_pml filters cells properly and station output matches wavefield at a GLL node."""
    pml = {"xmin": 1, "xmax": 1, "ymin": 1, "ymax": 1, "zmin": 1, "zmax": 1}
    # At N=2 on [0,4000] with 4 cells, node (2,2,2) corner is at (2000, 2000, 2000)
    st = """{
        "enabled": True,
        "fields": ["displacement", "velocity", "acceleration", "strain"],
        "dt_s": 0.05,
        "precision": "float64",
        "stations": [{"name": "GLL", "x_m": 2000.0, "y_m": 2000.0, "z_m": 2000.0}],
    }"""
    counts = {}
    for inc in (False, True):
        case_dir = tmp_path / f"pml_{inc}"
        wf = f"""{{
            "enabled": True,
            "fields": ["displacement", "velocity", "acceleration", "strain"],
            "dt_s": 0.05,
            "precision": "float64",
            "include_pml": {inc},
        }}"""
        _run_preprocess(
            case_dir,
            _make_config(
                force_vector=[0.6, 0.3, 0.7],
                wavefield_output=wf,
                station_output=st,
                n_ranks=1,
                pml=pml,
            ),
            4,
            4,
            4,
            (4000.0, 4000.0, 4000.0),
        )
        _run_solver(case_dir, backend="mpi", n_ranks=1)
        with h5py.File(case_dir / "output" / "wavefield_map_0.h5", "r") as mf:
            counts[inc] = int(mf.attrs["n_output_cell"])

    assert counts[False] == 8
    assert counts[True] == 64

    # Verify station sample matches wavefield record at exact cell/GLL node for canonical cell.
    case_dir = tmp_path / "pml_True"
    with h5py.File(case_dir / "config.h5", "r") as cf:
        canon_cell = int(cf["output/stations/canonical_cell_ids"][0])
        strain_cells = np.asarray(cf["output/stations/strain_cell_ids"])
        weights = np.asarray(cf["output/stations/canonical_weights"][0])
        gll_node = int(np.argmax(weights))
        strain_entry = int(np.flatnonzero(strain_cells == canon_cell)[0])
    with h5py.File(case_dir / "output" / "wavefield_map_0.h5", "r") as mf:
        gids = np.asarray(mf["output_cell_global_ids"])
        wf_idx = int(np.flatnonzero(gids == canon_cell)[0])
    with h5py.File(case_dir / "output" / "stations.h5", "r") as sf:
        step = int(sf["steps"][-1])
        with h5py.File(case_dir / "output" / f"record_0_{step}.h5", "r") as rf:
            for field in ("displacement", "velocity", "acceleration"):
                np.testing.assert_allclose(
                    sf[field][-1, 0], rf[field][0, wf_idx, gll_node], rtol=1e-5, atol=1e-12
                )
            np.testing.assert_allclose(
                sf["strain"][-1, strain_entry],
                rf["strain"][0, wf_idx, gll_node],
                rtol=1e-4,
                atol=1e-10,
            )


def test_interface_station_strain_jump_and_cpu_cuda_consistency(tmp_path: Path) -> None:
    """Welded interface station preserves normal strain jump and matches CPU-MPI vs CUDA."""
    wf = '{"enabled": False}'
    st = """{
        "enabled": True,
        "fields": ["displacement", "velocity", "acceleration", "strain"],
        "dt_s": 0.05,
        "precision": "float64",
        "stations": [{"name": "IFACE", "x_m": 2250.0, "y_m": 2250.0, "z_m": 2000.0}],
    }"""
    cfg_text = _make_config(
        force_vector=[0.2, 0.3, 1.0],
        wavefield_output=wf,
        station_output=st,
        n_ranks=2,
        layered_z=2000.0,
    )
    cpu_dir = tmp_path / "cpu"
    _run_preprocess(cpu_dir, cfg_text, 4, 4, 4, (4000.0, 4000.0, 4000.0))
    _run_solver(cpu_dir, backend="mpi", n_ranks=2)

    with h5py.File(cpu_dir / "output" / "stations.h5", "r") as sf:
        assert int(sf.attrs["n_stations"]) == 1
        assert int(sf.attrs["n_strain_entries"]) == 2
        vp_sides = np.asarray(sf["strain_vp_m_s"])
        assert vp_sides[0] != vp_sides[1]
        strain = np.asarray(sf["strain"], dtype=np.float64)
        e_zz_diff = float(np.linalg.norm(strain[:, 0, 2] - strain[:, 1, 2]))
        e_zz_norm = float(np.linalg.norm(strain[:, :, 2]))
        assert e_zz_norm > 0.0
        assert e_zz_diff / e_zz_norm > 0.05, "Expected distinct normal strain across interface"
        cpu_disp = np.asarray(sf["displacement"], dtype=np.float64)
        cpu_strain = strain

    bin_dir = _resolve_bin_dir()
    if (bin_dir / "gf_solver_elastic_cuda").is_file() and _cuda_gpu_available():
        cuda_dir = tmp_path / "cuda"
        _run_preprocess(cuda_dir, cfg_text, 4, 4, 4, (4000.0, 4000.0, 4000.0))
        _run_solver(cuda_dir, backend="cuda", n_ranks=1)
        with h5py.File(cuda_dir / "output" / "stations.h5", "r") as sf:
            cuda_disp = np.asarray(sf["displacement"], dtype=np.float64)
            cuda_strain = np.asarray(sf["strain"], dtype=np.float64)
        rel_disp = float(np.linalg.norm(cuda_disp - cpu_disp) / np.linalg.norm(cpu_disp))
        rel_strain = float(np.linalg.norm(cuda_strain - cpu_strain) / np.linalg.norm(cpu_strain))
        assert rel_disp < 1.0e-4, f"CPU vs CUDA disp rel_l2={rel_disp:.3e}"
        assert rel_strain < 1.0e-4, f"CPU vs CUDA strain rel_l2={rel_strain:.3e}"
