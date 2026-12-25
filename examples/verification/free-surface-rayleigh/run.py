#!/usr/bin/env python3
"""Exact analytical Rayleigh surface-wave verification on an elastic half-space.

Directly verifies:
  1. Free-surface zero-traction boundary condition (sigma_xz = sigma_yz = sigma_zz = 0 at z = 0).
  2. Exact Rayleigh phase velocity c_R.
  3. Retrograde elliptical polarization and horizontal-displacement sign reversal with depth.
  4. All 8 configurable output fields against the exact analytical solution.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.mesh_gen import create_rectilinear_hex_mesh  # noqa: E402
from preprocess.gll_geometry import compute_gll_geometry, gll_quadrature_points  # noqa: E402
from preprocess.topology_reader import TopologyData  # noqa: E402
from tools.gmsh_to_hdf5 import extract_topology  # noqa: E402

ALL_FIELDS = (
    "displacement",
    "velocity",
    "acceleration",
    "strain",
    "stress",
    "rotation",
    "divergence",
    "pressure",
)


def solve_rayleigh_speed(vp_m_s: float, vs_m_s: float) -> float:
    """Solve the exact Rayleigh secular equation for phase speed c_R."""
    ratio_sq = (vs_m_s / vp_m_s) ** 2

    def secular(xi: float) -> float:
        return (2.0 - xi**2) ** 2 - 4.0 * np.sqrt(1.0 - xi**2) * np.sqrt(1.0 - ratio_sq * xi**2)

    xi_rayleigh = float(brentq(secular, 0.5, 0.999999, xtol=1.0e-15, rtol=1.0e-15))
    return xi_rayleigh * vs_m_s


def rayleigh_fields(
    coords: npt.NDArray[np.float64],
    time_s: float,
    *,
    vp_m_s: float = 5000.0,
    vs_m_s: float = 3000.0,
    density_kg_m3: float = 2700.0,
    wavelength_m: float = 4000.0,
    amplitude_m: float = 1.0,
) -> dict[str, npt.NDArray[np.float64]]:
    """Evaluate exact analytical Rayleigh wave fields (z positive downward)."""
    rayleigh_speed = solve_rayleigh_speed(vp_m_s, vs_m_s)
    wavenumber = 2.0 * np.pi / wavelength_m
    omega_rad_s = wavenumber * rayleigh_speed
    decay_p = wavenumber * np.sqrt(1.0 - (rayleigh_speed / vp_m_s) ** 2)
    decay_s = wavenumber * np.sqrt(1.0 - (rayleigh_speed / vs_m_s) ** 2)
    denom = wavenumber**2 + decay_s**2

    coeff_x_s = -2.0 * decay_p * decay_s / denom
    coeff_z_p = -decay_p / wavenumber
    coeff_z_s = 2.0 * decay_p * wavenumber / denom

    x_coord = coords[:, 0]
    z_coord = coords[:, 2]
    exp_p = np.exp(-decay_p * z_coord)
    exp_s = np.exp(-decay_s * z_coord)

    profile_x = amplitude_m * (exp_p + coeff_x_s * exp_s)
    dprofile_x_dz = amplitude_m * (-decay_p * exp_p - decay_s * coeff_x_s * exp_s)
    profile_z = amplitude_m * (coeff_z_p * exp_p + coeff_z_s * exp_s)
    dprofile_z_dz = amplitude_m * (-decay_p * coeff_z_p * exp_p - decay_s * coeff_z_s * exp_s)

    phase = wavenumber * x_coord - omega_rad_s * time_s
    cos_phase = np.cos(phase)
    sin_phase = np.sin(phase)

    zeros = np.zeros_like(x_coord)
    displacement = np.column_stack([profile_x * cos_phase, zeros, profile_z * sin_phase])
    velocity = np.column_stack(
        [omega_rad_s * profile_x * sin_phase, zeros, -omega_rad_s * profile_z * cos_phase]
    )
    acceleration = np.column_stack(
        [
            -(omega_rad_s**2) * profile_x * cos_phase,
            zeros,
            -(omega_rad_s**2) * profile_z * sin_phase,
        ]
    )

    dux_dx = -wavenumber * profile_x * sin_phase
    dux_dz = dprofile_x_dz * cos_phase
    duz_dx = wavenumber * profile_z * cos_phase
    duz_dz = dprofile_z_dz * sin_phase

    strain = np.column_stack([dux_dx, zeros, duz_dz, zeros, 0.5 * (dux_dz + duz_dx), zeros])
    divergence = dux_dx + duz_dz
    rotation = np.column_stack([zeros, 0.5 * (dux_dz - duz_dx), zeros])

    shear_modulus_pa = density_kg_m3 * vs_m_s**2
    lambda_pa = density_kg_m3 * vp_m_s**2 - 2.0 * shear_modulus_pa
    stress = np.column_stack(
        [
            lambda_pa * divergence + 2.0 * shear_modulus_pa * strain[:, 0],
            lambda_pa * divergence,
            lambda_pa * divergence + 2.0 * shear_modulus_pa * strain[:, 2],
            zeros,
            2.0 * shear_modulus_pa * strain[:, 4],
            zeros,
        ]
    )
    pressure = -(stress[:, 0] + stress[:, 1] + stress[:, 2]) / 3.0
    return {
        "displacement": displacement,
        "velocity": velocity,
        "acceleration": acceleration,
        "strain": strain,
        "stress": stress,
        "rotation": rotation,
        "divergence": divergence,
        "pressure": pressure,
    }


def _stretched_z_edges(
    lz_m: float = 24000.0, n_z: int = 24, min_dz_m: float = 300.0
) -> npt.NDArray[np.float64]:
    # Solve geometric growth ratio so sum(min_dz_m * ratio^i, i=0..n_z-1) = lz_m.
    def residual(ratio: float) -> float:
        return min_dz_m * (ratio**n_z - 1.0) / (ratio - 1.0) - lz_m

    growth = float(brentq(residual, 1.001, 1.5))
    dz_values = min_dz_m * growth ** np.arange(n_z)
    edges = np.concatenate([[0.0], np.cumsum(dz_values)])
    edges[-1] = lz_m
    return edges


def _relative_l2(candidate: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]) -> float:
    return float(
        np.linalg.norm((candidate - reference).ravel())
        / max(np.linalg.norm(reference.ravel()), 1.0e-300)
    )


def _resolve_solver(backend: str) -> tuple[str, Path]:
    if backend == "auto":
        try:
            subprocess.run(
                ["nvidia-smi"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            backend = "cuda"
        except (FileNotFoundError, subprocess.CalledProcessError):
            backend = "cpu"
    bin_dir = Path(os.environ.get("SEM_BIN_DIR", PROJECT_ROOT / "bin"))
    executable = "sem_solver_elastic_cuda" if backend == "cuda" else "sem_solver_elastic_mpi"
    solver_path = bin_dir / executable
    if not solver_path.is_file():
        raise FileNotFoundError(f"Solver binary not found: {solver_path}")
    return backend, solver_path


def run_case(*, backend: str = "auto", duration_s: float = 1.5, solver_dt_s: float = 0.002) -> int:
    vp_m_s = 5000.0
    vs_m_s = 3000.0
    density_kg_m3 = 2700.0
    wavelength_m = 4000.0
    rayleigh_speed = solve_rayleigh_speed(vp_m_s, vs_m_s)
    wavenumber = 2.0 * np.pi / wavelength_m

    # Self-check exact analytical zero traction at z = 0 before launching solver.
    sample_surface = np.column_stack(
        [np.linspace(0.0, wavelength_m, 16, endpoint=False), np.zeros(16), np.zeros(16)]
    )
    surface_exact = rayleigh_fields(
        sample_surface,
        0.0,
        vp_m_s=vp_m_s,
        vs_m_s=vs_m_s,
        density_kg_m3=density_kg_m3,
        wavelength_m=wavelength_m,
    )
    sxx_max = float(np.max(np.abs(surface_exact["stress"][:, 0])))
    if float(np.max(np.abs(surface_exact["stress"][:, [2, 4, 5]]))) / sxx_max > 1.0e-12:
        raise AssertionError("Analytical Rayleigh solution violates free-surface zero traction")

    resolved_backend, solver_path = _resolve_solver(backend)
    order = 4
    ngll = order + 1
    nx_elements, ny_elements, nz_elements = 8, 2, 24
    lx_m, ly_m, lz_m = wavelength_m, 1000.0, 24000.0
    x_edges = np.linspace(0.0, lx_m, nx_elements + 1)
    y_edges = np.linspace(0.0, ly_m, ny_elements + 1)
    z_edges = _stretched_z_edges(lz_m=lz_m, n_z=nz_elements, min_dz_m=300.0)

    gll_points = gll_quadrature_points(order)
    min_spacing = float(np.min(np.diff(z_edges))) * 0.5 * float(np.min(np.diff(gll_points)))
    cfl_number = solver_dt_s * vp_m_s / min_spacing
    if cfl_number >= 0.45:
        raise ValueError(f"CFL {cfl_number:.3f} >= 0.45; reduce --dt")

    mesh = create_rectilinear_hex_mesh(x_edges, y_edges, z_edges)
    topology_dict = extract_topology(mesh)
    topology = TopologyData(
        n_vertex=topology_dict["vertex_to_coord"].shape[0],
        n_edge=topology_dict["edge_to_vertex"].shape[0],
        n_surface=topology_dict["surface_to_edge"].shape[0],
        n_cell=topology_dict["cell_to_surface"].shape[0],
        vertex_to_coord=topology_dict["vertex_to_coord"],
        edge_to_vertex=topology_dict["edge_to_vertex"],
        surface_to_edge=topology_dict["surface_to_edge"],
        cell_to_surface=topology_dict["cell_to_surface"],
    )
    coords, jacobian, dxi_dx, geom_mass = compute_gll_geometry(topology, order)

    n_cells = nx_elements * ny_elements * nz_elements
    iz_grid, iy_grid, ix_grid = np.meshgrid(
        np.arange(nz_elements), np.arange(ny_elements), np.arange(nx_elements), indexing="ij"
    )
    cell_ix = ix_grid.ravel()
    cell_iy = iy_grid.ravel()
    cell_iz = iz_grid.ravel()

    gll_i, gll_j, gll_k = np.meshgrid(
        np.arange(ngll), np.arange(ngll), np.arange(ngll), indexing="ij"
    )
    nx_nodes = nx_elements * order  # periodic in x
    ny_nodes = ny_elements * order  # periodic in y
    nz_nodes = nz_elements * order + 1  # non-periodic in z (free surface z=0, deep bottom z=lz)
    global_ix = (cell_ix[:, None, None, None] * order + gll_i[None, ...]) % nx_nodes
    global_iy = (cell_iy[:, None, None, None] * order + gll_j[None, ...]) % ny_nodes
    global_iz = cell_iz[:, None, None, None] * order + gll_k[None, ...]
    node_ids = ((global_iz * ny_nodes + global_iy) * nx_nodes + global_ix).astype(np.int32)
    n_unique_nodes = nx_nodes * ny_nodes * nz_nodes

    unique_coords = np.empty((n_unique_nodes, 3), dtype=np.float64)
    unique_coords[node_ids.ravel()] = coords.reshape(-1, 3)

    shear_modulus_pa = density_kg_m3 * vs_m_s**2
    lambda_pa = density_kg_m3 * vp_m_s**2 - 2.0 * shear_modulus_pa
    n_intervals = round(duration_s / solver_dt_s)
    final_step = 1 + n_intervals
    nsteps = final_step + 1
    station_stride = 5

    tmp_root = PROJECT_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="rayleigh_") as work_str:
        work_dir = Path(work_str)
        (work_dir / "partitions").mkdir()
        (work_dir / "output").mkdir()
        (work_dir / "log").mkdir()

        # Build depth-profile stations at x=1000 m, y=500 m.
        station_depths = [0.0, 400.0, 800.0, 1500.0, 3000.0]
        station_coords = np.array(
            [[1000.0, 500.0, depth] for depth in station_depths], dtype=np.float64
        )
        station_cell_ids = []
        station_xi = []
        station_weights = []
        for point in station_coords:
            # Find owning element in rectilinear grid.
            ix = int(
                np.clip(np.searchsorted(x_edges, point[0], side="right") - 1, 0, nx_elements - 1)
            )
            iy = int(
                np.clip(np.searchsorted(y_edges, point[1], side="right") - 1, 0, ny_elements - 1)
            )
            iz = int(
                np.clip(np.searchsorted(z_edges, point[2], side="right") - 1, 0, nz_elements - 1)
            )
            cell_id = (iz * ny_elements + iy) * nx_elements + ix
            xi = 2.0 * (point[0] - x_edges[ix]) / (x_edges[ix + 1] - x_edges[ix]) - 1.0
            eta = 2.0 * (point[1] - y_edges[iy]) / (y_edges[iy + 1] - y_edges[iy]) - 1.0
            zeta = 2.0 * (point[2] - z_edges[iz]) / (z_edges[iz + 1] - z_edges[iz]) - 1.0
            # Evaluate 1D Lagrange basis weights at (xi, eta, zeta).
            weights_1d = []
            for coord in (xi, eta, zeta):
                basis = np.ones(ngll, dtype=np.float64)
                for m in range(ngll):
                    for n in range(ngll):
                        if m != n:
                            basis[m] *= (coord - gll_points[n]) / (gll_points[m] - gll_points[n])
                weights_1d.append(basis)
            weight_3d = np.einsum(
                "i,j,k->ijk", weights_1d[0], weights_1d[1], weights_1d[2]
            ).ravel()
            station_cell_ids.append(cell_id)
            station_xi.append([xi, eta, zeta])
            station_weights.append(weight_3d)

        with h5py.File(work_dir / "config.h5", "w") as config_file:
            simulation = config_file.create_group("simulation")
            simulation.attrs.update(
                title="free_surface_rayleigh",
                polynomial_order=order,
                solver_dt=solver_dt_s,
                output_dt_s=solver_dt_s * final_step,
                snapshot_stride=final_step,
                nsteps=nsteps,
                cfl_safety=0.5,
                snapshot_precision="float64",
                restart_dt_s=0.0,
                log_stride=final_step,
                nx_elements=nx_elements,
                ny_elements=ny_elements,
                nz_elements=nz_elements,
            )
            wf_grp = config_file.create_group("output/wavefield")
            wf_grp.attrs.update(
                enabled=1,
                dt_s=solver_dt_s * final_step,
                stride=final_step,
                precision="float64",
                include_pml=1,
                fields=",".join(ALL_FIELDS),
            )
            st_grp = config_file.create_group("output/stations")
            st_grp.attrs.update(
                enabled=1,
                dt_s=solver_dt_s * station_stride,
                stride=station_stride,
                precision="float64",
                fields="displacement",
                n_stations=len(station_depths),
                n_strain_entries=0,
            )
            st_grp.create_dataset(
                "names",
                data=np.asarray(
                    [f"Z_{int(depth)}M".encode("ascii") for depth in station_depths], dtype="S8"
                ),
                compression=None,
            )
            st_grp.create_dataset("coords", data=station_coords, compression=None)
            st_grp.create_dataset(
                "canonical_cell_ids",
                data=np.asarray(station_cell_ids, dtype=np.int64),
                compression=None,
            )
            st_grp.create_dataset(
                "canonical_weights",
                data=np.asarray(station_weights, dtype=np.float64),
                compression=None,
            )
            config_file.create_group("domain").attrs.update(
                xmin=0.0, xmax=lx_m, ymin=0.0, ymax=ly_m, zmin=0.0, zmax=lz_m
            )
            source = config_file.create_group("source")
            source.attrs.update(x=0.0, y=0.0, z=0.0)
            source.create_dataset(
                "stf_t", data=np.array([0.0], dtype=np.float64), compression=None
            )
            source.create_dataset(
                "stf_values", data=np.array([0.0], dtype=np.float64), compression=None
            )
            cells_grp = source.create_group("cells")
            cells_grp.create_dataset(
                "cell_ids", data=np.array([0], dtype=np.int64), compression=None
            )
            cells_grp.create_dataset(
                "weights", data=np.zeros((1, ngll**3), dtype=np.float64), compression=None
            )

        shape = (n_cells, ngll, ngll, ngll)
        with h5py.File(work_dir / "partitions" / "partition_0.h5", "w") as part_file:
            part_file.create_group("partition").create_dataset(
                "local_cell_ids", data=np.arange(n_cells, dtype=np.int64), compression=None
            )
            part_file.create_group("partition/exchange")
            field = part_file.create_group("field/cell")
            field.attrs["n_rank_node"] = n_unique_nodes
            field.create_dataset("mass", data=density_kg_m3 * geom_mass, compression=None)
            field.create_dataset("jacobian", data=jacobian, compression=None)
            field.create_dataset("density", data=np.full(shape, density_kg_m3), compression=None)
            field.create_dataset("vp", data=np.full(shape, vp_m_s), compression=None)
            field.create_dataset("vs", data=np.full(shape, vs_m_s), compression=None)
            field.create_dataset("mu", data=np.full(shape, shear_modulus_pa), compression=None)
            field.create_dataset("lambda", data=np.full(shape, lambda_pa), compression=None)
            field.create_dataset("damping", data=np.zeros(shape), compression=None)
            field.create_dataset("dxi_dx", data=dxi_dx, compression=None)
            field.create_dataset("coords", data=coords, compression=None)
            field.create_dataset("local_cell2global_node", data=node_ids, compression=None)
            field.create_dataset("local_cell2rank_node", data=node_ids, compression=None)

        initial = rayleigh_fields(
            unique_coords,
            0.0,
            vp_m_s=vp_m_s,
            vs_m_s=vs_m_s,
            density_kg_m3=density_kg_m3,
            wavelength_m=wavelength_m,
        )
        with h5py.File(work_dir / "output" / "restart_0.h5", "w") as restart_file:
            restart_file.attrs["rank"] = 0
            restart_file.attrs["ngll"] = ngll
            restart_file.attrs["use_global_dof"] = 1
            restart_file.attrs["n_rank_node"] = n_unique_nodes
            restart_file.attrs["step"] = 1
            restart_file.attrs["time_s"] = 0.0
            restart_file.create_dataset(
                "displacement", data=initial["displacement"].ravel(), compression=None
            )
            restart_file.create_dataset(
                "velocity", data=initial["velocity"].ravel(), compression=None
            )
            restart_file.create_dataset(
                "acceleration", data=initial["acceleration"].ravel(), compression=None
            )
            restart_file.create_dataset(
                "pml_damping", data=np.zeros(n_unique_nodes), compression=None
            )

        subprocess.run(
            [str(solver_path), "--output-dir", "output", "--resume"],
            cwd=work_dir,
            check=True,
            capture_output=True,
            text=True,
        )

        elapsed_time_s = (final_step - 1) * solver_dt_s
        node_exact = rayleigh_fields(
            unique_coords,
            elapsed_time_s,
            vp_m_s=vp_m_s,
            vs_m_s=vs_m_s,
            density_kg_m3=density_kg_m3,
            wavelength_m=wavelength_m,
        )
        flat_coords = coords.reshape(-1, 3)
        cell_exact = rayleigh_fields(
            flat_coords,
            elapsed_time_s,
            vp_m_s=vp_m_s,
            vs_m_s=vs_m_s,
            density_kg_m3=density_kg_m3,
            wavelength_m=wavelength_m,
        )

        with h5py.File(work_dir / "output" / f"record_0_{final_step}.h5", "r") as record:
            nodal_data = {
                name: np.asarray(record[name][0], dtype=np.float64)
                for name in ("displacement", "velocity", "acceleration")
            }
            cell_data = {
                name: np.asarray(record[name][0], dtype=np.float64)
                for name in ("strain", "stress", "rotation", "divergence", "pressure")
            }
        with h5py.File(work_dir / "output" / "stations.h5", "r") as station_file:
            station_disp = np.asarray(station_file["displacement"], dtype=np.float64)
            station_steps = np.asarray(station_file["steps"], dtype=np.int64)

    all_passed = True
    print(
        f"=== free-surface-rayleigh backend={resolved_backend} c_R={rayleigh_speed:.4f} m/s t={elapsed_time_s:.3f} s ==="
    )
    for field_name in ("displacement", "velocity", "acceleration"):
        err = _relative_l2(nodal_data[field_name], node_exact[field_name])
        ok = np.all(np.isfinite(nodal_data[field_name])) and err <= 5.0e-3
        all_passed = all_passed and ok
        print(f"  {field_name:>13} (rel_l2): {err:.4e} (limit 5.0e-3) {'PASS' if ok else 'FAIL'}")
    for field_name in ("strain", "stress", "rotation", "divergence", "pressure"):
        measured = cell_data[field_name]
        measured_flat = (
            measured.reshape(-1)
            if field_name in ("divergence", "pressure")
            else measured.reshape(-1, measured.shape[-1])
        )
        err = _relative_l2(measured_flat, cell_exact[field_name])
        ok = np.all(np.isfinite(measured_flat)) and err <= 5.0e-3
        all_passed = all_passed and ok
        print(f"  {field_name:>13} (rel_l2): {err:.4e} (limit 5.0e-3) {'PASS' if ok else 'FAIL'}")

    # Free-surface zero-traction check at z = 0.
    stress_flat = cell_data["stress"].reshape(-1, 6)
    surface_mask = np.abs(flat_coords[:, 2]) < 1.0e-6
    surface_stress = stress_flat[surface_mask]
    traction_ratio = float(
        np.max(np.abs(surface_stress[:, [2, 4, 5]])) / np.max(np.abs(surface_stress[:, 0]))
    )
    ok = traction_ratio <= 5.0e-3
    all_passed = all_passed and ok
    print(
        f"  zero_traction (z=0)  : {traction_ratio:.4e} (limit 5.0e-3) {'PASS' if ok else 'FAIL'}"
    )

    # Phase velocity check from surface u_z Fourier mode.
    node_surface = np.abs(unique_coords[:, 2]) < 1.0e-6
    uz_surface = nodal_data["displacement"][node_surface, 2]
    x_surface = unique_coords[node_surface, 0]
    proj_sem = complex(np.mean(uz_surface * np.exp(-1j * wavenumber * x_surface)))
    proj_ref = complex(
        np.mean(node_exact["displacement"][node_surface, 2] * np.exp(-1j * wavenumber * x_surface))
    )
    phase_error = float(np.angle(proj_sem / proj_ref))
    measured_speed = rayleigh_speed - phase_error / (wavenumber * elapsed_time_s)
    speed_rel_err = abs(measured_speed - rayleigh_speed) / rayleigh_speed
    ok = speed_rel_err <= 1.0e-3
    all_passed = all_passed and ok
    print(
        f"  phase_speed_err      : {speed_rel_err:.4e} (c_R_meas={measured_speed:.4f}, "
        f"limit 1.0e-3) {'PASS' if ok else 'FAIL'}"
    )

    # Retrograde elliptical polarization & depth sign reversal check using station traces.
    station_times = (station_steps - 1) * solver_dt_s
    # Cross-correlation phase between surface u_x and u_z over recorded window.
    surface_ux = station_disp[:, 0, 0]
    surface_uz = station_disp[:, 0, 2]
    omega_rad_s = wavenumber * rayleigh_speed
    fourier_basis = np.exp(-1j * omega_rad_s * station_times)
    phase_ux = np.angle(np.vdot(fourier_basis, surface_ux))
    phase_uz = np.angle(np.vdot(fourier_basis, surface_uz))
    # Analytical: u_x ~ +cos(kx - wt), u_z ~ -sin(kx - wt) -> angle(u_z/u_x) = -pi/2 (Wait: sign depends on kx).
    # Compare directly against exact analytical station traces!
    exact_station_ux_0 = rayleigh_fields(
        station_coords[0:1],
        0.0,
        vp_m_s=vp_m_s,
        vs_m_s=vs_m_s,
        density_kg_m3=density_kg_m3,
        wavelength_m=wavelength_m,
    )["displacement"][0, 0]
    exact_station_ux_1500 = rayleigh_fields(
        station_coords[3:4],
        0.0,
        vp_m_s=vp_m_s,
        vs_m_s=vs_m_s,
        density_kg_m3=density_kg_m3,
        wavelength_m=wavelength_m,
    )["displacement"][0, 0]
    retro_diff = float(np.angle(np.exp(1j * ((phase_uz - phase_ux) - (-np.pi / 2.0)))))
    ratio_sem = float(
        np.dot(station_disp[:, 3, 0], station_disp[:, 0, 0])
        / np.dot(station_disp[:, 0, 0], station_disp[:, 0, 0])
    )
    ratio_ref = float(exact_station_ux_1500 / exact_station_ux_0)
    ok = (abs(retro_diff) < 0.05) and (ratio_sem < 0.0) and (abs(ratio_sem - ratio_ref) < 0.02)
    all_passed = all_passed and ok
    print(
        f"  retrograde_phase_err : {abs(retro_diff):.4e} rad | "
        f"ux(1.5km)/ux(0)={ratio_sem:.4f} (exact {ratio_ref:.4f}) {'PASS' if ok else 'FAIL'}"
    )
    print(f"VERDICT: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--dt", type=float, default=0.002)
    args = parser.parse_args()
    return run_case(backend=args.backend, duration_s=args.duration, solver_dt_s=args.dt)


if __name__ == "__main__":
    raise SystemExit(main())
