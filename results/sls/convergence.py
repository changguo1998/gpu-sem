"""SLS viscoelastic C-PML thickness scan, error decomposition, and wide-domain diagnosis.

Sub-studies:
  1. ``pml_scan``: Fixed 20x12x12 km physical interior with 5/7/10-layer C-PML
     for both ``bulk`` (Q_kappa=20) and ``joint`` (Q_mu=Q_kappa=20) at identical
     element size (1 km) and solver_dt (16.67 ms).
  2. ``wide_decomp``: Expanded 26x18x18 km physical interior separating
     timestep dispersion (dt=16.67 ms vs 8.33 ms), C-PML thickness (5 vs 7
     layers), and spatial refinement (``joint_fine``, h=2/3 km, dt=8.33 ms).
  3. ``surface_wide``: Expanded 34x34x15 mesh with 5-layer C-PML for the
     layered and homogeneous viscoelastic half-space models to diagnose the
     pt2 (2.54 km) residual shift after the SLS memory-stress update fix.

Runs single-GPU CUDA solves in temporary directories under ``tmp/sls-conv/``
and cleans each workspace immediately after extracting receiver traces.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import meshio
import numpy as np
from scipy.spatial import cKDTree

from tools.gmsh_to_hdf5 import extract_topology, write_topology

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SLS_DIR = Path(__file__).resolve().parent
SURFACE_ARCHIVE_FILES = (
    "halfspace.npz",
    "halfspace-reference.npz",
    "layer.npz",
    "layer-reference.npz",
)


def _resolve_solver(binary_name: str) -> Path:
    candidates: list[Path] = []
    bin_dir_env = os.environ.get("SEM_BIN_DIR")
    if bin_dir_env:
        candidates.append(Path(bin_dir_env) / binary_name)
    candidates.append(PROJECT_ROOT / "bin" / binary_name)
    candidates.append(PROJECT_ROOT / "bin-debug" / binary_name)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return PROJECT_ROOT / "bin" / binary_name


def _require_reference_python() -> Path:
    configured = os.environ.get("REFERENCE_SOLVER_PYTHON")
    candidate = (
        Path(configured)
        if configured
        else PROJECT_ROOT / "reference_solvers" / ".venv" / "bin" / "python"
    )
    if not (candidate.is_file() and os.access(candidate, os.X_OK)):
        raise FileNotFoundError(
            f"Reference solver Python not found or not executable: {candidate}. "
            "Run reference_solvers/fetch.sh and reference_solvers/build.sh, "
            "or set REFERENCE_SOLVER_PYTHON."
        )
    return candidate


def _require_surface_archives(archive_dir: Path) -> None:
    missing = [name for name in SURFACE_ARCHIVE_FILES if not (archive_dir / name).is_file()]
    if missing:
        missing_list = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing archived PyFK surface_wide files in {archive_dir}: {missing_list}. "
            "Archived PyFK .npz files are not stored in the repository; pass "
            "--archive-dir <dir> or run only pml_scan / wide_decomp."
        )


def _compute_reference_seiscl(
    tau_times: np.ndarray,
    stf_t: np.ndarray,
    stf_values: np.ndarray,
    offsets_m: np.ndarray,
    output_time_s: np.ndarray,
    padding: int = 8,
) -> np.ndarray:
    """Call reference_solvers/.venv viscoelastic.sls_3d in a clean subprocess."""
    reference_python = _require_reference_python()
    with tempfile.TemporaryDirectory(prefix="seiscl_ref_") as ref_dir:
        input_path = Path(ref_dir) / "input.npz"
        output_path = Path(ref_dir) / "output.npz"
        np.savez(
            input_path,
            tau_times=tau_times,
            stf_t=stf_t,
            stf_values=stf_values,
            offsets_m=offsets_m,
            output_time_s=output_time_s,
        )
        script = (
            "import sys, numpy as np\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT / 'reference_solvers')!r})\n"
            "import viscoelastic as cl\n"
            f"archive = np.load({str(input_path)!r})\n"
            "stf_dt = float(archive['stf_t'][1] - archive['stf_t'][0])\n"
            "vals = cl.sls_3d(5000, 3000, 2700, 1.0, archive['tau_times'], stf_dt, "
            f"archive['offsets_m'], archive['stf_values'], 0, 'displacement', {padding})\n"
            "idx = np.rint(archive['output_time_s'] / stf_dt).astype(int)\n"
            "np.testing.assert_allclose(idx * stf_dt, archive['output_time_s'], atol=1e-9)\n"
            f"np.savez({str(output_path)!r}, pred=vals[idx])\n"
        )
        subprocess.run([str(reference_python), "-c", script], check=True)
        return np.asarray(np.load(output_path)["pred"], dtype=np.float64)


def _write_rectilinear_topology(
    model_path: Path, x_coords: np.ndarray, y_coords: np.ndarray, z_coords: np.ndarray
) -> None:
    """Write a rectilinear hexahedral mesh topology to model.h5 (GMSH ordering)."""
    nvert_x = len(x_coords)
    nvert_y = len(y_coords)
    nvert_z = len(z_coords)
    vertices = np.array(
        [[x_val, y_val, z_val] for z_val in z_coords for y_val in y_coords for x_val in x_coords],
        dtype=np.float64,
    )
    hex_cells = []
    for k in range(nvert_z - 1):
        for j in range(nvert_y - 1):
            for i in range(nvert_x - 1):
                v000 = k * nvert_y * nvert_x + j * nvert_x + i
                v100 = v000 + 1
                v110 = v000 + nvert_x + 1
                v010 = v000 + nvert_x
                v001 = v000 + nvert_y * nvert_x
                v101 = v001 + 1
                v111 = v001 + nvert_x + 1
                v011 = v001 + nvert_x
                hex_cells.append([v000, v100, v110, v010, v001, v101, v111, v011])
    mesh = meshio.Mesh(vertices, [("hexahedron", np.asarray(hex_cells, dtype=np.int64))])
    topology = extract_topology(mesh)
    write_topology(str(model_path), topology)


def _write_fullspace_config(
    work_dir: Path,
    *,
    name: str,
    nx_elements: int,
    ny_elements: int,
    nz_elements: int,
    lx_m: float,
    ly_m: float,
    lz_m: float,
    pml_layers: int,
    source_xyz_m: tuple[float, float, float],
    cfl_safety: float,
    q_mu: float,
    q_kappa: float,
    n_ranks: int = 8,
    output_dt_s: float = 0.05,
    total_duration_s: float = 6.0,
) -> None:
    config_text = f"""
import numpy as np
title = {name!r}
nx_elements = {nx_elements}
ny_elements = {ny_elements}
nz_elements = {nz_elements}
lx = {lx_m!r}
ly = {ly_m!r}
lz = {lz_m!r}
polynomial_order = 4
output_dt_s = {output_dt_s!r}
total_duration_s = {total_duration_s!r}
cfl_safety = {cfl_safety!r}
log_stride = 100
restart_dt_s = 0.0
storage_limit_gb = 400.0
n_ranks = {n_ranks}
source_x_m = {source_xyz_m[0]!r}
source_y_m = {source_xyz_m[1]!r}
source_z_m = {source_xyz_m[2]!r}
source_force_vector = [1.0, 0.0, 0.0]
source_force_amplitude_n = 1.0e18
f0_for_pml_hz = 1.0
snapshot_precision = "float32"
wavefield_output = {{
    "enabled": True,
    "fields": ["displacement"],
    "dt_s": {output_dt_s!r},
    "precision": "float32",
    "include_pml": True,
}}
pml_thickness = dict(
    xmin={pml_layers}, xmax={pml_layers},
    ymin={pml_layers}, ymax={pml_layers},
    zmin={pml_layers}, zmax={pml_layers},
)
def stf_func(time_s):
    phase = np.pi * (time_s - 1.2)
    return source_force_amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))
def vp_m_s(x_m, y_m, z_m): return 5000.0
def vs_m_s(x_m, y_m, z_m): return 3000.0
def density_kg_m3(x_m, y_m, z_m): return 2700.0
q_mu = {q_mu!r}
q_kappa = {q_kappa!r}
n_sls = 3
attenuation_reference_frequency_hz = 1.0
"""
    (work_dir / "config.py").write_text(config_text.lstrip(), encoding="utf-8")


def _extract_traces(
    work_dir: Path,
    *,
    n_ranks: int,
    target_offsets_m: np.ndarray,
    expected_frames: int,
    use_mpi: bool,
) -> dict[str, np.ndarray]:
    with h5py.File(work_dir / "config.h5", "r") as cfg:
        source_xyz = np.array(
            [cfg["source"].attrs[axis] for axis in ("x", "y", "z")], dtype=np.float64
        )
        stf_values = np.asarray(cfg["source/stf_values"], dtype=np.float64)
        stf_t = np.asarray(cfg["source/stf_t"], dtype=np.float64)
        solver_dt_s = float(cfg["simulation"].attrs["solver_dt"])
        snapshot_stride = int(cfg["simulation"].attrs["snapshot_stride"])
    steps = np.arange(expected_frames) * snapshot_stride
    time_s = steps * solver_dt_s

    with h5py.File(work_dir / "model.h5", "r") as model:
        cells = model["field/cell"]
        if len(cells["tau_sigma"]) > 1 and np.any(
            np.abs(cells["tau_epsilon_mu"][0] - cells["tau_epsilon_mu"][-1]) > 1.0e-12
        ):
            rows = [0, len(cells["tau_sigma"]) - 1]
            tau_times = np.stack(
                [
                    cells[f"tau_{key}"][rows].reshape(len(rows), -1, 3)[:, 0]
                    for key in ("sigma", "epsilon_mu", "epsilon_kappa")
                ],
                axis=1,
            )
        else:
            tau_times = np.stack(
                [
                    cells[f"tau_{key}"][0].reshape(-1, 3)[0]
                    for key in ("sigma", "epsilon_mu", "epsilon_kappa")
                ],
                axis=0,
            )

    part_coords = []
    for rank_index in range(n_ranks):
        with h5py.File(work_dir / "partitions" / f"partition_{rank_index}.h5", "r") as part:
            part_coords.append(np.asarray(part["field/cell/coords"], dtype=np.float64))

    record_ranks = range(n_ranks) if use_mpi else range(1)
    rank_node_coords = []
    for rank_index in record_ranks:
        with h5py.File(work_dir / "output" / f"wavefield_map_{rank_index}.h5", "r") as wmap:
            output_cell_local = np.asarray(wmap["output_cell_local"], dtype=np.int64)
            cell2output_node = np.asarray(wmap["output_cell2output_node"], dtype=np.int64).ravel()
            n_output_node = int(wmap.attrs["n_output_node"])
            p_start = int(wmap.attrs["source_partition_start"])
            p_count = int(wmap.attrs["source_partition_count"])
        merged_coords = np.concatenate(part_coords[p_start : p_start + p_count], axis=0)
        selected_coords = merged_coords[output_cell_local].reshape(-1, 3)
        node_coords = np.empty((n_output_node, 3), dtype=np.float64)
        node_coords[cell2output_node] = selected_coords
        rank_node_coords.append(node_coords)

    all_coords = np.concatenate(rank_node_coords, axis=0)
    targets = source_xyz[None, :] + target_offsets_m
    distances, indices = cKDTree(all_coords).query(targets)
    if float(np.max(distances)) >= 1.0e-5:
        raise RuntimeError(f"Receiver mismatch: {distances}")

    stops = np.cumsum([len(arr) for arr in rank_node_coords])
    displacement = np.full((expected_frames, len(indices), 3), np.nan, dtype=np.float64)
    start = 0
    for rank_index, stop in enumerate(stops):
        mask = (indices >= start) & (indices < stop)
        local = indices[mask] - start
        start = stop
        if local.size == 0:
            continue
        unique_local, inverse = np.unique(local, return_inverse=True)
        for frame_index, step in enumerate(steps):
            rec_path = work_dir / "output" / f"record_{rank_index}_{step}.h5"
            with h5py.File(rec_path, "r") as record:
                displacement[frame_index, mask] = np.asarray(
                    record["displacement"][0], dtype=np.float64
                )[unique_local][inverse]
    if not np.all(np.isfinite(displacement)):
        raise RuntimeError("Non-finite displacement extracted in SLS convergence")
    return {
        "source": source_xyz,
        "xyz": all_coords[indices],
        "offsets": all_coords[indices] - source_xyz[None, :],
        "time_s": time_s,
        "stf_t": stf_t,
        "stf_values": stf_values,
        "tau_times": tau_times,
        "solver_dt_s": np.array(solver_dt_s),
        "snapshot_stride": np.array(snapshot_stride),
        "displacement": displacement,
    }


def _run_fullspace_case(
    spec: dict[str, object], cache_dir: Path, work_parent: Path | None = None
) -> dict[str, np.ndarray]:
    name = str(spec["name"])
    cache_path = cache_dir / f"{name}.npz"
    if cache_path.is_file():
        return dict(np.load(cache_path))

    use_default_root = work_parent is None
    tmp_root = PROJECT_ROOT / "tmp" / "sls-conv" if use_default_root else work_parent
    tmp_root.mkdir(parents=True, exist_ok=True)
    use_mpi = bool(spec.get("use_mpi", False))
    n_ranks = int(spec.get("n_ranks", 8))
    try:
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"{name}_") as work_str:
            work_dir = Path(work_str)
            (work_dir / "log").mkdir(parents=True)
            (work_dir / "output").mkdir(parents=True)
            nx_elements = int(spec["nx"])
            ny_elements = int(spec["ny"])
            nz_elements = int(spec["nz"])
            lx_m = float(spec["lx"])
            ly_m = float(spec["ly"])
            lz_m = float(spec["lz"])
            _write_fullspace_config(
                work_dir,
                name=name,
                nx_elements=nx_elements,
                ny_elements=ny_elements,
                nz_elements=nz_elements,
                lx_m=lx_m,
                ly_m=ly_m,
                lz_m=lz_m,
                pml_layers=int(spec["pml"]),
                source_xyz_m=tuple(spec["source"]),
                cfl_safety=float(spec["cfl_safety"]),
                q_mu=float(spec["q_mu"]),
                q_kappa=float(spec["q_kappa"]),
                n_ranks=n_ranks,
            )
            _write_rectilinear_topology(
                work_dir / "model.h5",
                np.linspace(0.0, lx_m, nx_elements + 1),
                np.linspace(0.0, ly_m, ny_elements + 1),
                np.linspace(0.0, lz_m, nz_elements + 1),
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(PROJECT_ROOT)
            env["OMP_NUM_THREADS"] = "8"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["NUMPY_MADVISE_HUGEPAGE"] = "0"
            env["SEM_BIN_DIR"] = env.get("SEM_BIN_DIR", str(PROJECT_ROOT / "bin"))
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"import sys; sys.path.insert(0, {str(work_dir)!r}); from preprocess import cli; cli.main()",
                ],
                cwd=work_dir,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            if use_mpi:
                solver_path = _resolve_solver("sem_solver_viscoelastic_mpi")
                cmd = ["mpirun", "-n", str(n_ranks), str(solver_path), "--output-dir", "output"]
            else:
                solver_path = _resolve_solver("sem_solver_viscoelastic_cuda")
                cmd = [str(solver_path), "--output-dir", "output"]
            subprocess.run(cmd, cwd=work_dir, check=True, capture_output=True, text=True)
            data = _extract_traces(
                work_dir,
                n_ranks=n_ranks,
                target_offsets_m=np.asarray(spec["offsets"], dtype=np.float64),
                expected_frames=120,
                use_mpi=use_mpi,
            )
    finally:
        if use_default_root:
            try:
                tmp_root.rmdir()
            except OSError:
                pass
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **data)
    return data


def _trace_metrics(
    obs: np.ndarray, ref: np.ndarray, time_s: np.ndarray, late_split_s: float | None = None
) -> dict[str, float]:
    ref_norm = float(np.linalg.norm(ref))
    diff = obs - ref
    rel_l2 = float(np.linalg.norm(diff) / ref_norm)
    scale = float(np.dot(obs.ravel(), ref.ravel()) / np.dot(ref.ravel(), ref.ravel()))
    fitted = float(np.linalg.norm(obs - scale * ref) / ref_norm)
    corr = float(np.corrcoef(obs.ravel(), ref.ravel())[0, 1])

    dom_comp = int(np.argmax(np.linalg.norm(ref, axis=0)))
    cross_correlation = np.correlate(obs[:, dom_comp], ref[:, dom_comp], mode="full")
    peak_idx = int(np.argmax(cross_correlation))
    lag_samples = float(peak_idx - (len(time_s) - 1))
    if 0 < peak_idx < len(cross_correlation) - 1:
        corr_left = float(cross_correlation[peak_idx - 1])
        corr_center = float(cross_correlation[peak_idx])
        corr_right = float(cross_correlation[peak_idx + 1])
        denom = corr_left - 2.0 * corr_center + corr_right
        if abs(denom) > 1.0e-30:
            lag_samples += 0.5 * (corr_left - corr_right) / denom
    lag_ms = lag_samples * float(time_s[1] - time_s[0]) * 1000.0

    result = {
        "rel_l2": rel_l2,
        "fitted_rel_l2": fitted,
        "scale": scale,
        "corr": corr,
        "lag_ms": lag_ms,
        "early_l2": float("nan"),
        "late_l2": float("nan"),
    }
    if late_split_s is not None:
        early_mask = time_s < late_split_s
        late_mask = time_s >= late_split_s
        result["early_l2"] = float(np.linalg.norm(diff[early_mask]) / ref_norm)
        result["late_l2"] = float(np.linalg.norm(diff[late_mask]) / ref_norm)
    return result


def _run_surface_wide_case(
    name: str, cache_dir: Path, archive_dir: Path = SLS_DIR, work_parent: Path | None = None
) -> dict[str, np.ndarray]:
    """Run expanded 34x34x15 viscoelastic half-space (5-layer C-PML, exact mesh spacing)."""
    cache_path = cache_dir / f"{name}.npz"
    if cache_path.is_file():
        return dict(np.load(cache_path))

    is_layered = name == "layer_wide"
    base_npz = np.load(archive_dir / ("layer.npz" if is_layered else "halfspace.npz"))
    orig_source = base_npz["source"]
    orig_offsets = base_npz["xyz"] - orig_source[None, :]

    # Keep exact element sizes matching archived benchmarks:
    # dx=dy=10000/22; layer uses dz_top=500, dz_lower=450; halfspace uses uniform 5000/11.
    dx_m = 10000.0 / 22.0
    extra_xy_per_side = 6  # +2 PML layers + 4 extra physical elements per side
    nx_new = 22 + 2 * extra_xy_per_side  # 34
    ny_new = 22 + 2 * extra_xy_per_side  # 34
    nz_new = 11 + 4  # 15 (+2 PML layers + 2 extra physical z layers)
    lx_new = nx_new * dx_m
    ly_new = ny_new * dx_m
    if is_layered:
        lz_new = 500.0 + (nz_new - 1) * 450.0
        z_coords = np.concatenate(([0.0], np.linspace(500.0, lz_new, nz_new, dtype=np.float64)))
        interface_line = "LAYER_INTERFACE_DEPTH_M = 500.0\n"
    else:
        dz_uniform = 5000.0 / 11.0
        lz_new = nz_new * dz_uniform
        z_coords = np.linspace(0.0, lz_new, nz_new + 1, dtype=np.float64)
        interface_line = ""
    x_coords = np.linspace(0.0, lx_new, nx_new + 1, dtype=np.float64)
    y_coords = np.linspace(0.0, ly_new, ny_new + 1, dtype=np.float64)
    shift_xy = extra_xy_per_side * dx_m
    new_source = (
        float(orig_source[0] + shift_xy),
        float(orig_source[1] + shift_xy),
        float(orig_source[2]),
    )

    vp_top = 2500.0 if is_layered else 5000.0
    vs_top = 1500.0 if is_layered else 3000.0
    rho_top = 2200.0 if is_layered else 2700.0
    q_mu_expr = "lambda z: np.where(z <= 500.0 + 1.0e-6, 40.0, 70.0)" if is_layered else "20.0"

    config_text = f"""
import numpy as np
title = {name!r}
{interface_line}nx_elements = {nx_new}
ny_elements = {ny_new}
nz_elements = {nz_new}
lx = {lx_new!r}
ly = {ly_new!r}
lz = {lz_new!r}
polynomial_order = 4
output_dt_s = 0.01
total_duration_s = 2.5
cfl_safety = 0.5
log_stride = 100
restart_dt_s = 0.0
snapshot_precision = "float32"
storage_limit_gb = 200.0
n_ranks = 16
pml_thickness = {{"xmin": 5, "xmax": 5, "ymin": 5, "ymax": 5, "zmin": 0, "zmax": 5}}
source_x_m = {new_source[0]!r}
source_y_m = {new_source[1]!r}
source_z_m = {new_source[2]!r}
source_force_vector = [0.0, 0.0, 1.0]
source_force_amplitude_n = 1.0e20
f0_for_pml_hz = 1.0
wavefield_output = {{
    "enabled": True,
    "fields": ["displacement"],
    "dt_s": 0.01,
    "precision": "float32",
    "include_pml": True,
}}
def stf_func(t_s):
    phase = np.pi * 1.0 * (t_s - 1.0)
    return source_force_amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))
def vp_m_s(x_m, y_m, z_m):
    return np.where(z_m <= 500.0 + 1.0e-6, {vp_top!r}, 5000.0)
def vs_m_s(x_m, y_m, z_m):
    return np.where(z_m <= 500.0 + 1.0e-6, {vs_top!r}, 3000.0)
def density_kg_m3(x_m, y_m, z_m):
    return np.where(z_m <= 500.0 + 1.0e-6, {rho_top!r}, 2700.0)
q_mu = {q_mu_expr}
q_kappa = 20.0
n_sls = 3
attenuation_reference_frequency_hz = 1.0
"""
    use_default_root = work_parent is None
    tmp_root = PROJECT_ROOT / "tmp" / "sls-conv" if use_default_root else work_parent
    tmp_root.mkdir(parents=True, exist_ok=True)
    solver_path = _resolve_solver("sem_solver_viscoelastic_cuda")
    try:
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"{name}_") as work_str:
            work_dir = Path(work_str)
            (work_dir / "log").mkdir(parents=True)
            (work_dir / "output").mkdir(parents=True)
            (work_dir / "config.py").write_text(config_text.lstrip(), encoding="utf-8")
            _write_rectilinear_topology(work_dir / "model.h5", x_coords, y_coords, z_coords)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(PROJECT_ROOT)
            env["OMP_NUM_THREADS"] = "8"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["NUMPY_MADVISE_HUGEPAGE"] = "0"
            env["SEM_BIN_DIR"] = env.get("SEM_BIN_DIR", str(PROJECT_ROOT / "bin"))
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"import sys; sys.path.insert(0, {str(work_dir)!r}); from preprocess import cli; cli.main()",
                ],
                cwd=work_dir,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [str(solver_path), "--output-dir", "output"],
                cwd=work_dir,
                check=True,
                capture_output=True,
                text=True,
            )
            data = _extract_traces(
                work_dir,
                n_ranks=16,
                target_offsets_m=orig_offsets,
                expected_frames=250,
                use_mpi=False,
            )
    finally:
        if use_default_root:
            try:
                tmp_root.rmdir()
            except OSError:
                pass
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **data)
    return data


def _build_fullspace_specs() -> list[dict[str, object]]:
    bulk_offsets = np.array([[5000.0, 0.0, 0.0], [10000.0, 0.0, 0.0]])
    joint_offsets = np.array([[3000.0, 4000.0, 0.0], [5000.0, 0.0, 0.0], [0.0, 5000.0, 0.0]])
    specs: list[dict[str, object]] = []

    # Sub-study 1: fixed 20x12x12 km interior, C-PML thickness 5 / 7 / 10 layers
    for label, q_mu, q_kappa, offsets in (
        ("bulk", 1.0e9, 20.0, bulk_offsets),
        ("joint", 20.0, 20.0, joint_offsets),
    ):
        for pml in (5, 7, 10):
            shift = (pml - 5) * 1000.0
            specs.append(
                {
                    "group": "pml_scan",
                    "name": f"{label}_pml{pml}",
                    "nx": 20 + 2 * pml,
                    "ny": 12 + 2 * pml,
                    "nz": 12 + 2 * pml,
                    "lx": (20 + 2 * pml) * 1000.0,
                    "ly": (12 + 2 * pml) * 1000.0,
                    "lz": (12 + 2 * pml) * 1000.0,
                    "pml": pml,
                    "source": (9500.0 + shift, 11500.0 + shift, 11500.0 + shift),
                    "cfl_safety": 0.5,
                    "q_mu": q_mu,
                    "q_kappa": q_kappa,
                    "offsets": offsets,
                    "use_mpi": False,
                }
            )

    # Sub-study 2: expanded 26x18x18 km interior, timestep + PML thickness decomposition
    for label, q_mu, q_kappa, offsets in (
        ("bulk", 1.0e9, 20.0, bulk_offsets),
        ("joint", 20.0, 20.0, joint_offsets),
    ):
        for pml, cfl_safety, tag in (
            (5, 0.5, "pml5_dt1"),
            (5, 0.25, "pml5_dt2"),
            (7, 0.25, "pml7_dt2"),
        ):
            shift = (pml - 5) * 1000.0
            specs.append(
                {
                    "group": "wide_decomp",
                    "name": f"{label}_wide_{tag}",
                    "nx": 26 + 2 * pml,
                    "ny": 18 + 2 * pml,
                    "nz": 18 + 2 * pml,
                    "lx": (26 + 2 * pml) * 1000.0,
                    "ly": (18 + 2 * pml) * 1000.0,
                    "lz": (18 + 2 * pml) * 1000.0,
                    "pml": pml,
                    "source": (12500.0 + shift, 14500.0 + shift, 14500.0 + shift),
                    "cfl_safety": cfl_safety,
                    "q_mu": q_mu,
                    "q_kappa": q_kappa,
                    "offsets": offsets,
                    "use_mpi": False,
                }
            )

    # Sub-study 2b: spatial refinement at h = 2/3 km, 8-elem (5.33 km) PML, dt = 8.33 ms
    elem_size = 2000.0 / 3.0
    specs.append(
        {
            "group": "wide_decomp",
            "name": "joint_fine_h667",
            "nx": 44,
            "ny": 40,
            "nz": 38,
            "lx": 44 * elem_size,
            "ly": 40 * elem_size,
            "lz": 38 * elem_size,
            "pml": 8,
            "source": (16.5 * elem_size, 20.0 * elem_size, 19.0 * elem_size),
            "cfl_safety": 0.375,
            "q_mu": 20.0,
            "q_kappa": 20.0,
            "offsets": joint_offsets,
            "use_mpi": False,
            "n_ranks": 8,
        }
    )
    return specs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sections",
        nargs="*",
        choices=["pml_scan", "wide_decomp", "surface_wide"],
        help="Sub-studies to run (default: all)",
    )
    parser.add_argument("--archive-dir", type=Path, default=SLS_DIR)
    parser.add_argument("--output", type=Path, default=SLS_DIR / "convergence.csv")
    args = parser.parse_args(argv)
    selected = set(args.sections) if args.sections else {"pml_scan", "wide_decomp", "surface_wide"}

    if "pml_scan" in selected or "wide_decomp" in selected:
        _require_reference_python()
    if "surface_wide" in selected:
        _require_surface_archives(args.archive_dir)

    tmp_base = PROJECT_ROOT / "tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    specs = _build_fullspace_specs()

    # Keep cached SeisCL references keyed by (name_prefix, tau_hash)
    ref_cache: dict[str, np.ndarray] = {}
    pml10_cache: dict[str, dict[str, np.ndarray]] = {}

    with tempfile.TemporaryDirectory(dir=tmp_base, prefix="sls_conv_") as run_tmp_str:
        run_tmp = Path(run_tmp_str)
        work_parent = run_tmp / "work"
        cache_dir = run_tmp / "cache"
        work_parent.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        if "pml_scan" in selected:
            for spec in specs:
                if spec["group"] != "pml_scan":
                    continue
                name = str(spec["name"])
                label = name.split("_")[0]
                data = _run_fullspace_case(spec, cache_dir, work_parent=work_parent)
                ref_key = f"{label}_{len(data['stf_values'])}_{round(float(data['solver_dt_s']) * 1.0e6)}"
                if ref_key not in ref_cache:
                    ref_cache[ref_key] = _compute_reference_seiscl(
                        data["tau_times"],
                        data["stf_t"],
                        data["stf_values"],
                        data["offsets"],
                        data["time_s"],
                    )
                ref = ref_cache[ref_key]
                if name.endswith("_pml10"):
                    pml10_cache[label] = data
                for pt_idx in range(len(data["offsets"])):
                    metrics = _trace_metrics(
                        data["displacement"][:, pt_idx],
                        ref[:, pt_idx],
                        data["time_s"],
                        late_split_s=4.0,
                    )
                    rows.append(
                        {
                            "group": "pml_scan",
                            "case": name,
                            "reference": "SeisCL",
                            "point": pt_idx,
                            "solver_dt_ms": float(data["solver_dt_s"]) * 1000.0,
                            "rel_l2_percent": 100.0 * metrics["rel_l2"],
                            "fitted_rel_l2_percent": 100.0 * metrics["fitted_rel_l2"],
                            "early_l2_percent": 100.0 * metrics["early_l2"],
                            "late_l2_percent": 100.0 * metrics["late_l2"],
                            "scale": metrics["scale"],
                            "corr": metrics["corr"],
                            "lag_ms": metrics["lag_ms"],
                        }
                    )
                    print(
                        f"[pml_scan] {name:20s} pt{pt_idx} vs SeisCL: "
                        f"rel={100 * metrics['rel_l2']:.4f}% (early={100 * metrics['early_l2']:.4f}% "
                        f"late={100 * metrics['late_l2']:.4f}%) lag={metrics['lag_ms']:+.2f}ms",
                        flush=True,
                    )
            # Also compute pml5 / pml7 relative to pml10 control.
            for label in ("bulk", "joint"):
                if label not in pml10_cache:
                    continue
                ctrl = pml10_cache[label]
                for pml in (5, 7):
                    name = f"{label}_pml{pml}"
                    data = dict(np.load(cache_dir / f"{name}.npz"))
                    for pt_idx in range(len(data["offsets"])):
                        metrics = _trace_metrics(
                            data["displacement"][:, pt_idx],
                            ctrl["displacement"][:, pt_idx],
                            data["time_s"],
                            late_split_s=4.0,
                        )
                        rows.append(
                            {
                                "group": "pml_scan_vs_pml10",
                                "case": name,
                                "reference": f"{label}_pml10",
                                "point": pt_idx,
                                "solver_dt_ms": float(data["solver_dt_s"]) * 1000.0,
                                "rel_l2_percent": 100.0 * metrics["rel_l2"],
                                "fitted_rel_l2_percent": 100.0 * metrics["fitted_rel_l2"],
                                "early_l2_percent": 100.0 * metrics["early_l2"],
                                "late_l2_percent": 100.0 * metrics["late_l2"],
                                "scale": metrics["scale"],
                                "corr": metrics["corr"],
                                "lag_ms": metrics["lag_ms"],
                            }
                        )
                        print(
                            f"[vs_pml10] {name:20s} pt{pt_idx} vs pml10: "
                            f"rel={100 * metrics['rel_l2']:.4f}% (early={100 * metrics['early_l2']:.4f}% "
                            f"late={100 * metrics['late_l2']:.4f}%)",
                            flush=True,
                        )

        if "wide_decomp" in selected:
            for spec in specs:
                if spec["group"] != "wide_decomp":
                    continue
                name = str(spec["name"])
                label = name.split("_")[0]
                data = _run_fullspace_case(spec, cache_dir, work_parent=work_parent)
                ref_key = f"{label}_{len(data['stf_values'])}_{round(float(data['solver_dt_s']) * 1.0e6)}"
                if ref_key not in ref_cache:
                    ref_cache[ref_key] = _compute_reference_seiscl(
                        data["tau_times"],
                        data["stf_t"],
                        data["stf_values"],
                        data["offsets"],
                        data["time_s"],
                    )
                ref = ref_cache[ref_key]
                for pt_idx in range(len(data["offsets"])):
                    metrics = _trace_metrics(
                        data["displacement"][:, pt_idx],
                        ref[:, pt_idx],
                        data["time_s"],
                        late_split_s=4.0,
                    )
                    rows.append(
                        {
                            "group": "wide_decomp",
                            "case": name,
                            "reference": "SeisCL",
                            "point": pt_idx,
                            "solver_dt_ms": float(data["solver_dt_s"]) * 1000.0,
                            "rel_l2_percent": 100.0 * metrics["rel_l2"],
                            "fitted_rel_l2_percent": 100.0 * metrics["fitted_rel_l2"],
                            "early_l2_percent": 100.0 * metrics["early_l2"],
                            "late_l2_percent": 100.0 * metrics["late_l2"],
                            "scale": metrics["scale"],
                            "corr": metrics["corr"],
                            "lag_ms": metrics["lag_ms"],
                        }
                    )
                    print(
                        f"[wide_dec] {name:20s} pt{pt_idx} dt={float(data['solver_dt_s']) * 1000:.2f}ms: "
                        f"rel={100 * metrics['rel_l2']:.4f}% fit={100 * metrics['fitted_rel_l2']:.4f}% "
                        f"scale={metrics['scale']:.5f} lag={metrics['lag_ms']:+.2f}ms",
                        flush=True,
                    )

        if "surface_wide" in selected:
            for name, base_name in (("halfspace_wide", "halfspace"), ("layer_wide", "layer")):
                data = _run_surface_wide_case(
                    name, cache_dir, archive_dir=args.archive_dir, work_parent=work_parent
                )
                ref_npz = np.load(args.archive_dir / f"{base_name}-reference.npz")
                np.testing.assert_allclose(data["time_s"], ref_npz["time_s"], atol=1.0e-10)
                np.testing.assert_allclose(
                    data["xyz"] - data["source"],
                    ref_npz["xyz"] - np.load(args.archive_dir / f"{base_name}.npz")["source"],
                    atol=1.0e-4,
                )
                expected_times = ref_npz["times"]
                if expected_times.ndim == 3 and data["tau_times"].ndim == 2:
                    expected_times = expected_times[0]
                np.testing.assert_allclose(
                    data["tau_times"], expected_times, rtol=1.0e-10, atol=1.0e-12
                )
                for pt_idx in range(len(data["xyz"])):
                    metrics = _trace_metrics(
                        data["displacement"][:, pt_idx],
                        ref_npz["pred"][:, pt_idx],
                        data["time_s"],
                        late_split_s=None,
                    )
                    rows.append(
                        {
                            "group": "surface_wide",
                            "case": name,
                            "reference": "PyFK",
                            "point": pt_idx,
                            "solver_dt_ms": float(data["solver_dt_s"]) * 1000.0,
                            "rel_l2_percent": 100.0 * metrics["rel_l2"],
                            "fitted_rel_l2_percent": 100.0 * metrics["fitted_rel_l2"],
                            "early_l2_percent": float("nan"),
                            "late_l2_percent": float("nan"),
                            "scale": metrics["scale"],
                            "corr": metrics["corr"],
                            "lag_ms": metrics["lag_ms"],
                        }
                    )
                    print(
                        f"[surf_wid] {name:20s} pt{pt_idx}: "
                        f"rel={100 * metrics['rel_l2']:.4f}% fit={100 * metrics['fitted_rel_l2']:.4f}% "
                        f"scale={metrics['scale']:.5f} corr={metrics['corr']:.7f} lag={metrics['lag_ms']:+.3f}ms",
                        flush=True,
                    )

    fieldnames = [
        "group",
        "case",
        "reference",
        "point",
        "solver_dt_ms",
        "rel_l2_percent",
        "fitted_rel_l2_percent",
        "early_l2_percent",
        "late_l2_percent",
        "scale",
        "corr",
        "lag_ms",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
