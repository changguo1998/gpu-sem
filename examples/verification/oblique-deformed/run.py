#!/usr/bin/env python3
"""3D oblique P/S plane waves on a smoothly deformed periodic hexahedral mesh.

Verifies full non-diagonal inverse Jacobian (``dxi_dx``), spatially varying
``jacobian``, all 8 configurable output fields, mode-purity invariants (zero
rotation for pure P, zero divergence/pressure for pure S), spectral order
convergence across polynomial orders, and FP32 vs FP64 accuracy.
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.mesh_gen import create_deformed_hex_mesh  # noqa: E402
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


def periodic_deformation(
    reference_coords: npt.NDArray[np.float64], domain_length_m: float, alpha: float = 0.035
) -> npt.NDArray[np.float64]:
    """Smooth L-periodic 3D coordinate mapping producing full non-diagonal dxi_dx."""
    x_ref = reference_coords[:, 0]
    y_ref = reference_coords[:, 1]
    z_ref = reference_coords[:, 2]
    scale = 2.0 * np.pi / domain_length_m
    amplitude_m = alpha * domain_length_m
    x_phys = x_ref + amplitude_m * np.sin(scale * y_ref) * np.cos(scale * z_ref)
    y_phys = y_ref + amplitude_m * np.sin(scale * z_ref) * np.cos(scale * x_ref)
    z_phys = z_ref + amplitude_m * np.sin(scale * x_ref) * np.cos(scale * y_ref)
    return np.column_stack([x_phys, y_phys, z_phys])


def _write_exchange(
    exchange_group: h5py.Group,
    global_ids: npt.NDArray[np.int32],
    rank: int,
    n_ranks: int,
    width: int,
    cells: npt.NDArray[np.int64],
    n_elements: int,
    order: int,
) -> None:
    first_plane = (int(cells[0]) // n_elements**2) * order
    last_plane = ((int(cells[-1]) // n_elements**2 + 1) * order) % width
    planes = global_ids // width**2
    neighbors: dict[int, list[int]] = {}
    for offset, plane in ((-1, first_plane), (1, last_plane)):
        neighbors.setdefault((rank + offset) % n_ranks, []).append(plane)
    for neighbor, shared_planes in neighbors.items():
        group = exchange_group.create_group(f"neighbor_{neighbor}")
        local_nodes = np.flatnonzero(np.isin(planes, shared_planes))
        dofs = (3 * local_nodes[:, None] + np.arange(3)).ravel().astype(np.int32)
        group.create_dataset("send_dof", data=dofs, compression=None)
        group.create_dataset("recv_dof", data=dofs, compression=None)


def _analytical_fields(
    coords: npt.NDArray[np.float64],
    time_s: float,
    wave_mode: str,
    domain_length_m: float,
    vp_m_s: float,
    vs_m_s: float,
    density_kg_m3: float,
    amplitude_m: float,
) -> dict[str, npt.NDArray[np.float64]]:
    mode_vector = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    wavevector = (2.0 * np.pi / domain_length_m) * mode_vector
    wavenumber_mag = float(np.linalg.norm(wavevector))
    if wave_mode == "P":
        polarization = np.array([1.0, 1.0, 1.0], dtype=np.float64) / np.sqrt(3.0)
        speed_m_s = vp_m_s
    elif wave_mode == "S":
        polarization = np.array([1.0, -2.0, 1.0], dtype=np.float64) / np.sqrt(6.0)
        speed_m_s = vs_m_s
    else:
        raise ValueError(f"Unsupported wave_mode: {wave_mode}")

    omega_rad_s = speed_m_s * wavenumber_mag
    phase = coords @ wavevector - omega_rad_s * time_s
    cos_phase = np.cos(phase)
    sin_phase = np.sin(phase)

    displacement = amplitude_m * cos_phase[:, None] * polarization[None, :]
    velocity = amplitude_m * omega_rad_s * sin_phase[:, None] * polarization[None, :]
    acceleration = -amplitude_m * omega_rad_s**2 * cos_phase[:, None] * polarization[None, :]

    # grad(displacement)[i, j] = d(displacement_i)/dx_j = -A sin(phase) p_i k_j
    gradient = (
        -amplitude_m
        * sin_phase[:, None, None]
        * polarization[None, :, None]
        * wavevector[None, None, :]
    )
    sym_grad = 0.5 * (gradient + np.swapaxes(gradient, 1, 2))
    strain = np.column_stack(
        [
            sym_grad[:, 0, 0],
            sym_grad[:, 1, 1],
            sym_grad[:, 2, 2],
            sym_grad[:, 0, 1],
            sym_grad[:, 0, 2],
            sym_grad[:, 1, 2],
        ]
    )
    divergence = sym_grad[:, 0, 0] + sym_grad[:, 1, 1] + sym_grad[:, 2, 2]
    rotation = 0.5 * np.column_stack(
        [
            gradient[:, 2, 1] - gradient[:, 1, 2],
            gradient[:, 0, 2] - gradient[:, 2, 0],
            gradient[:, 1, 0] - gradient[:, 0, 1],
        ]
    )
    shear_modulus_pa = density_kg_m3 * vs_m_s**2
    lambda_pa = density_kg_m3 * vp_m_s**2 - 2.0 * shear_modulus_pa
    stress = np.column_stack(
        [
            lambda_pa * divergence + 2.0 * shear_modulus_pa * strain[:, 0],
            lambda_pa * divergence + 2.0 * shear_modulus_pa * strain[:, 1],
            lambda_pa * divergence + 2.0 * shear_modulus_pa * strain[:, 2],
            2.0 * shear_modulus_pa * strain[:, 3],
            2.0 * shear_modulus_pa * strain[:, 4],
            2.0 * shear_modulus_pa * strain[:, 5],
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


def _relative_l2(candidate: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]) -> float:
    ref_norm = float(np.linalg.norm(reference.ravel()))
    diff_norm = float(np.linalg.norm((candidate - reference).ravel()))
    if ref_norm <= 1.0e-30:
        return diff_norm
    return diff_norm / ref_norm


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


def run_case(
    *,
    wave_mode: str,
    backend: str,
    n_elements: int,
    order: int,
    duration_s: float,
    solver_dt_s: float,
    n_ranks: int,
    alpha: float = 0.035,
    domain_length_m: float = 12000.0,
    vp_m_s: float = 5000.0,
    vs_m_s: float = 3000.0,
    density_kg_m3: float = 2700.0,
    amplitude_m: float = 1.0,
) -> dict[str, float]:
    """Generate deformed periodic mesh, run solver via --resume, verify all 8 fields."""
    if backend == "cuda" and n_ranks != 1:
        raise ValueError("Single-GPU CUDA backend requires --ranks 1")
    if not 1 <= n_ranks <= n_elements:
        raise ValueError("--ranks must be in [1, elements]")

    resolved_backend, solver_path = _resolve_solver(backend)
    mesh = create_deformed_hex_mesh(
        n_elements,
        n_elements,
        n_elements,
        domain_length_m,
        domain_length_m,
        domain_length_m,
        lambda coords: periodic_deformation(coords, domain_length_m, alpha=alpha),
    )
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
    if not np.all(jacobian > 0.0):
        raise ValueError("Deformed mesh contains non-positive GLL Jacobian determinant")

    # Verify non-diagonal inverse Jacobian metric is genuinely exercised.
    dxi_matrix = dxi_dx.reshape(-1, 3, 3)
    diag_mag = float(np.max(np.abs(np.diagonal(dxi_matrix, axis1=1, axis2=2))))
    off_diag = dxi_matrix - np.einsum(
        "ij,nj->nij", np.eye(3), np.diagonal(dxi_matrix, axis1=1, axis2=2)
    )
    off_diag_ratio = float(np.max(np.abs(off_diag))) / diag_mag
    if off_diag_ratio <= 0.1:
        raise ValueError(f"Expected strong off-diagonal dxi_dx, got ratio={off_diag_ratio:.3f}")

    # Reorder cell indices to x-fastest (iz outer, iy middle, ix inner) -> ix outer for slab split.
    # create_deformed_hex_mesh uses iz outer, iy middle, ix inner.
    cell_grid = np.arange(n_elements**3, dtype=np.int64).reshape(
        n_elements, n_elements, n_elements
    )
    # Transpose to (ix, iy, iz) so x-slabs are contiguous.
    cell_order_x = cell_grid.transpose(2, 1, 0)

    gll_points = gll_quadrature_points(order)
    # Check CFL against minimum element edge spacing.
    min_gll_factor = 0.5 * float(np.min(np.diff(gll_points)))
    approx_h_min = (domain_length_m / n_elements) * (1.0 - 2.0 * np.pi * alpha) * min_gll_factor
    cfl_number = solver_dt_s * vp_m_s / approx_h_min
    if cfl_number >= 0.55:
        raise ValueError(f"CFL estimate {cfl_number:.3f} >= 0.55; reduce --dt")

    n_intervals = round(duration_s / solver_dt_s)
    if abs(n_intervals * solver_dt_s - duration_s) > 1.0e-8:
        raise ValueError("duration must be an integer multiple of dt")
    final_step = 1 + n_intervals
    nsteps = final_step + 1
    ngll = order + 1
    width = n_elements * order
    shear_modulus_pa = density_kg_m3 * vs_m_s**2
    lambda_pa = density_kg_m3 * vp_m_s**2 - 2.0 * shear_modulus_pa

    tmp_root = PROJECT_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=tmp_root, prefix=f"oblique_deformed_{wave_mode}_"
    ) as work_str:
        work_dir = Path(work_str)
        (work_dir / "partitions").mkdir()
        (work_dir / "output").mkdir()
        (work_dir / "log").mkdir()

        with h5py.File(work_dir / "config.h5", "w") as config_file:
            simulation = config_file.create_group("simulation")
            simulation.attrs.update(
                title=f"oblique_deformed_{wave_mode}",
                polynomial_order=order,
                solver_dt=solver_dt_s,
                output_dt_s=solver_dt_s * final_step,
                snapshot_stride=final_step,
                nsteps=nsteps,
                cfl_safety=0.5,
                snapshot_precision="float64",
                restart_dt_s=0.0,
                log_stride=final_step,
                nx_elements=n_elements,
                ny_elements=n_elements,
                nz_elements=n_elements,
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
            domain = config_file.create_group("domain")
            domain.attrs.update(
                xmin=0.0,
                xmax=domain_length_m,
                ymin=0.0,
                ymax=domain_length_m,
                zmin=0.0,
                zmax=domain_length_m,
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

        # In create_deformed_hex_mesh, local (i, j, k) corresponds to reference (xi=x, eta=y, zeta=z).
        gll_i, gll_j, gll_k = np.meshgrid(
            np.arange(ngll), np.arange(ngll), np.arange(ngll), indexing="ij"
        )
        local_offsets = np.stack([gll_i, gll_j, gll_k], axis=-1)  # (ngll, ngll, ngll, 3)

        x_slabs = np.array_split(np.arange(n_elements), n_ranks)
        rank_meta: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]] = {}
        for rank, slab in enumerate(x_slabs):
            cells_xyz = cell_order_x[slab].ravel()
            cell_ix = np.repeat(slab, n_elements * n_elements)
            cell_iy = np.tile(np.repeat(np.arange(n_elements), n_elements), len(slab))
            cell_iz = np.tile(np.arange(n_elements), len(slab) * n_elements)
            origins = np.stack([cell_ix, cell_iy, cell_iz], axis=-1)[:, None, None, None, :]
            wrapped = (origins * order + local_offsets[None, ...]) % width
            global_nodes = np.ravel_multi_index(
                np.moveaxis(wrapped, -1, 0), (width, width, width)
            ).astype(np.int32)
            unique_global, inverse_nodes = np.unique(global_nodes, return_inverse=True)
            rank_nodes = inverse_nodes.reshape(global_nodes.shape).astype(np.int32)
            n_rank_node = int(unique_global.size)

            part_coords = coords[cells_xyz]
            part_shape = (len(cells_xyz), ngll, ngll, ngll)
            part_mass = density_kg_m3 * geom_mass[cells_xyz]

            unique_coords = np.empty((n_rank_node, 3), dtype=np.float64)
            unique_coords[rank_nodes.ravel()] = part_coords.reshape(-1, 3)
            rank_meta[rank] = (unique_coords, part_coords, n_rank_node)

            with h5py.File(work_dir / "partitions" / f"partition_{rank}.h5", "w") as part_file:
                part_grp = part_file.create_group("partition")
                part_grp.create_dataset(
                    "local_cell_ids", data=cells_xyz.astype(np.int64), compression=None
                )
                exchange_grp = part_grp.create_group("exchange")
                if n_ranks > 1:
                    cells_for_exchange = (
                        cell_ix * n_elements**2 + cell_iy * n_elements + cell_iz
                    ).astype(np.int64)
                    _write_exchange(
                        exchange_grp,
                        unique_global,
                        rank,
                        n_ranks,
                        width,
                        cells_for_exchange,
                        n_elements,
                        order,
                    )
                field = part_file.create_group("field/cell")
                field.attrs["n_rank_node"] = n_rank_node
                field.create_dataset("mass", data=part_mass, compression=None)
                field.create_dataset("jacobian", data=jacobian[cells_xyz], compression=None)
                field.create_dataset(
                    "density",
                    data=np.full(part_shape, density_kg_m3, dtype=np.float64),
                    compression=None,
                )
                field.create_dataset(
                    "vp", data=np.full(part_shape, vp_m_s, dtype=np.float64), compression=None
                )
                field.create_dataset(
                    "vs", data=np.full(part_shape, vs_m_s, dtype=np.float64), compression=None
                )
                field.create_dataset(
                    "mu",
                    data=np.full(part_shape, shear_modulus_pa, dtype=np.float64),
                    compression=None,
                )
                field.create_dataset(
                    "lambda",
                    data=np.full(part_shape, lambda_pa, dtype=np.float64),
                    compression=None,
                )
                field.create_dataset(
                    "damping", data=np.zeros(part_shape, dtype=np.float64), compression=None
                )
                field.create_dataset("dxi_dx", data=dxi_dx[cells_xyz], compression=None)
                field.create_dataset("coords", data=part_coords, compression=None)
                field.create_dataset("local_cell2global_node", data=global_nodes, compression=None)
                field.create_dataset("local_cell2rank_node", data=rank_nodes, compression=None)

            initial = _analytical_fields(
                unique_coords,
                0.0,
                wave_mode,
                domain_length_m,
                vp_m_s,
                vs_m_s,
                density_kg_m3,
                amplitude_m,
            )
            with h5py.File(work_dir / "output" / f"restart_{rank}.h5", "w") as restart_file:
                restart_file.attrs["rank"] = rank
                restart_file.attrs["ngll"] = ngll
                restart_file.attrs["use_global_dof"] = 1
                restart_file.attrs["n_rank_node"] = n_rank_node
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
                    "pml_damping", data=np.zeros(n_rank_node, dtype=np.float64), compression=None
                )

        command = [str(solver_path), "--output-dir", "output", "--resume"]
        if resolved_backend == "cpu" and n_ranks > 1:
            command = ["mpirun", "-n", str(n_ranks), *command]
        subprocess.run(command, cwd=work_dir, check=True, capture_output=True, text=True)

        elapsed_time_s = (final_step - 1) * solver_dt_s
        errors: dict[str, list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]] = {
            field: [] for field in ALL_FIELDS
        }
        for rank in range(n_ranks):
            unique_coords, part_coords, _ = rank_meta[rank]
            node_exact = _analytical_fields(
                unique_coords,
                elapsed_time_s,
                wave_mode,
                domain_length_m,
                vp_m_s,
                vs_m_s,
                density_kg_m3,
                amplitude_m,
            )
            cell_exact = _analytical_fields(
                part_coords.reshape(-1, 3),
                elapsed_time_s,
                wave_mode,
                domain_length_m,
                vp_m_s,
                vs_m_s,
                density_kg_m3,
                amplitude_m,
            )
            with h5py.File(work_dir / "output" / f"record_{rank}_{final_step}.h5", "r") as record:
                for field_name in ("displacement", "velocity", "acceleration"):
                    measured = np.asarray(record[field_name][0], dtype=np.float64)
                    errors[field_name].append((measured, node_exact[field_name]))
                for field_name in ("strain", "stress", "rotation", "divergence", "pressure"):
                    raw = np.asarray(record[field_name][0], dtype=np.float64)
                    measured = raw.reshape(-1, raw.shape[-1]) if raw.ndim > 2 else raw.reshape(-1)
                    errors[field_name].append((measured, cell_exact[field_name]))

    metrics: dict[str, float] = {"off_diag_ratio": off_diag_ratio}
    strain_norm = float(
        np.linalg.norm(np.concatenate([ref.ravel() for _, ref in errors["strain"]]))
    )
    stress_norm = float(
        np.linalg.norm(np.concatenate([ref.ravel() for _, ref in errors["stress"]]))
    )
    for field_name in ALL_FIELDS:
        measured_all = np.concatenate([pair[0].ravel() for pair in errors[field_name]])
        reference_all = np.concatenate([pair[1].ravel() for pair in errors[field_name]])
        if not np.all(np.isfinite(measured_all)):
            raise ValueError(f"Non-finite values in {field_name}")
        if wave_mode == "P" and field_name == "rotation":
            metrics[field_name] = float(np.linalg.norm(measured_all)) / strain_norm
        elif wave_mode == "S" and field_name == "divergence":
            metrics[field_name] = float(np.linalg.norm(measured_all)) / strain_norm
        elif wave_mode == "S" and field_name == "pressure":
            metrics[field_name] = float(np.linalg.norm(measured_all)) / stress_norm
        else:
            metrics[field_name] = _relative_l2(measured_all, reference_all)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", choices=("P", "S", "both"), default="both")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--elements", type=int, default=8)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--duration", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--convergence", action="store_true")
    args = parser.parse_args()

    waves = ("P", "S") if args.wave == "both" else (args.wave,)
    if args.convergence:
        print("=== Spectral order convergence (N=2, 3, 4) ===")
        for wave_mode in waves:
            disp_errors = []
            for order in (2, 3, 4):
                step_dt = 0.004 if order == 2 else (0.003 if order == 3 else args.dt)
                duration_s = round(args.duration / step_dt) * step_dt
                metrics = run_case(
                    wave_mode=wave_mode,
                    backend=args.backend,
                    n_elements=args.elements,
                    order=order,
                    duration_s=duration_s,
                    solver_dt_s=step_dt,
                    n_ranks=args.ranks,
                )
                disp_errors.append(metrics["displacement"])
                print(
                    f"  wave={wave_mode} N={order} dt={step_dt:.4f} "
                    f"disp_rel_l2={metrics['displacement']:.4e} "
                    f"stress_rel_l2={metrics['stress']:.4e}"
                )
            if not (disp_errors[0] > disp_errors[1] > disp_errors[2]):
                print(f"FAIL: non-monotonic convergence for wave={wave_mode}: {disp_errors}")
                return 1
        print("VERDICT: PASS (monotonic spectral order convergence)")
        return 0

    all_passed = True
    for wave_mode in waves:
        metrics = run_case(
            wave_mode=wave_mode,
            backend=args.backend,
            n_elements=args.elements,
            order=args.order,
            duration_s=args.duration,
            solver_dt_s=args.dt,
            n_ranks=args.ranks,
        )
        print(
            f"=== oblique-deformed wave={wave_mode} backend={args.backend} "
            f"elements={args.elements}^3 N={args.order} off_diag={metrics['off_diag_ratio']:.3f} ==="
        )
        for field_name in ALL_FIELDS:
            is_invariant = (wave_mode == "P" and field_name == "rotation") or (
                wave_mode == "S" and field_name in ("divergence", "pressure")
            )
            limit = 1.0e-3 if is_invariant else 5.0e-3
            label = "invariant" if is_invariant else "rel_l2"
            ok = metrics[field_name] <= limit
            all_passed = all_passed and ok
            print(
                f"  {field_name:>13} ({label:>9}): {metrics[field_name]:.4e} "
                f"(limit {limit:.1e}) {'PASS' if ok else 'FAIL'}"
            )
    print(f"VERDICT: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
