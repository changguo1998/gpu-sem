#!/usr/bin/env python3
"""Group 5: Strict free-surface point force to buried receiver Lamb verification.

Domain: x in [-6000, 6000] m, y in [-6000, 6000] m, z in [0, 6000] m,
        regular cubic cells h = 250 m (48x48x24 = 55,296 cells), order 4 (NGLL = 5),
        top face z = 0 free, all 6 faces free (no PML, damping = 0 strictly verified).
Source: A = (0, 0, 0) m strict surface load (vertical & horizontal radial),
        2 Hz Ricker wavelet, t0 = 0.75 s, 0..2.0 s (earliest side reflection ~2.76 s > 2.0 s).
Receiver: B = (1000, 750, 500) m.
Analytical reference: Johnson (1974) step response computed with source=B, receiver=A,
        transposed directly (no extra sign flip), projected to (e_r, e_t, e_z).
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
from scipy.signal import fftconvolve

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.mesh_gen import create_rectilinear_hex_mesh  # noqa: E402
from examples._shared.sem_output import load_station_output  # noqa: E402
from examples.canonical.halfspace import reference  # noqa: E402
from preprocess.config_writer import write_config  # noqa: E402
from preprocess.gll_geometry import compute_gll_geometry  # noqa: E402
from preprocess.partition import compute_global_cell2global_node, compute_per_rank  # noqa: E402
from preprocess.source_locator import locate_source  # noqa: E402
from preprocess.station_locator import locate_stations  # noqa: E402
from preprocess.topology_reader import TopologyData  # noqa: E402
from tools.gmsh_to_hdf5 import extract_topology  # noqa: E402

VP_M_S = 4000.0
VS_M_S = 2300.0
DENSITY_KG_M3 = 2500.0
SOURCE_A = np.array([0.0, 0.0, 0.0], dtype=np.float64)
RECEIVER_B = np.array([1000.0, 750.0, 500.0], dtype=np.float64)
E_RADIAL = np.array([0.8, 0.6, 0.0], dtype=np.float64)
E_TRANSVERSE = np.array([-0.6, 0.8, 0.0], dtype=np.float64)
E_VERTICAL = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def ricker_wavelet(
    time_s: np.ndarray, f0_hz: float = 2.0, t0_s: float = 0.75, amplitude_n: float = 1.0
) -> np.ndarray:
    phase = np.pi * f0_hz * (time_s - t0_s)
    return amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))


def integrate_batched_general(
    integrand,
    lower: float,
    upper: float,
    nodes: np.ndarray,
    weights: np.ndarray,
    args: tuple,
    n_seg: int,
) -> np.ndarray:
    """Vectorized version of reference._integrate_segments valid for arbitrary azimuth phi."""
    if upper <= lower:
        return np.zeros((3, 3), dtype=np.float64)
    theta, phi, radius, vp, vs, density, time_s = args
    edges = np.linspace(lower, upper, n_seg + 1)
    half = np.diff(edges) * 0.5
    midpoint = (edges[:-1] + edges[1:]) * 0.5
    parameter = (midpoint[:, None] + half[:, None] * nodes).ravel()
    quad_weights = (half[:, None] * weights).ravel()

    branch_cut = integrand is reference._integrand_s_branch
    p_wave = integrand is reference._integrand_p
    speed = vp if p_wave else vs
    radicand = (time_s / radius) ** 2 - 1.0 / speed**2 - parameter**2
    if branch_cut:
        denom = np.sqrt(-radicand + 0.0j)
        contour = -(time_s / radius) * np.sin(theta) + denom.real * np.cos(theta)
        active = radicand < 0.0
    else:
        denom = np.sqrt(radicand + 0.0j)
        contour = -(time_s / radius) * np.sin(theta) + 1j * denom * np.cos(theta)
        active = radicand > 0.0

    eta_a = np.sqrt(1.0 / vp**2 + parameter**2 - contour**2 + 0.0j)
    eta_b = np.sqrt(1.0 / vs**2 + parameter**2 - contour**2 + 0.0j)
    gamma = eta_b**2 + parameter**2 - contour**2
    sigma = gamma**2 + 4.0 * eta_b * eta_a * (contour**2 - parameter**2)
    cphi = np.cos(phi)
    sphi = np.sin(phi)
    p2q2 = parameter**2 + contour**2

    mat = np.zeros((len(parameter), 3, 3), dtype=np.complex128)
    if p_wave:
        mat[:, 0, 0] = 2.0 * eta_b * (p2q2 * cphi**2 - parameter**2)
        mat[:, 0, 1] = 2.0 * eta_b * p2q2 * sphi * cphi
        mat[:, 0, 2] = 2.0 * contour * eta_b * eta_a * cphi
        mat[:, 1, 0] = mat[:, 0, 1]
        mat[:, 1, 1] = 2.0 * eta_b * (p2q2 * sphi**2 - parameter**2)
        mat[:, 1, 2] = 2.0 * contour * eta_a * eta_b * sphi
        mat[:, 2, 0] = contour * gamma * cphi
        mat[:, 2, 1] = contour * gamma * sphi
        mat[:, 2, 2] = eta_a * gamma
        factor = eta_a / sigma / denom
    else:
        g4ab = gamma - 4.0 * eta_a * eta_b
        mat[:, 0, 0] = (eta_b**2 * gamma - g4ab * (p2q2 * sphi**2 - parameter**2)) / eta_b
        mat[:, 0, 1] = p2q2 * g4ab * sphi * cphi / eta_b
        mat[:, 0, 2] = -contour * gamma * cphi
        mat[:, 1, 0] = mat[:, 0, 1]
        mat[:, 1, 1] = (eta_b**2 * gamma - g4ab * (p2q2 * cphi**2 - parameter**2)) / eta_b
        mat[:, 1, 2] = -contour * gamma * sphi
        mat[:, 2, 0] = -2.0 * contour * eta_a * eta_b * cphi
        mat[:, 2, 1] = -2.0 * contour * eta_a * eta_b * sphi
        mat[:, 2, 2] = 2.0 * eta_a * (contour**2 - parameter**2)
        factor = eta_b / sigma / denom

    values = factor[:, None, None] * mat
    values = values.imag if branch_cut else values.real
    values[~active] = 0.0
    mu = density * vs**2
    return np.sum(values * quad_weights[:, None, None], axis=0) / (np.pi**2 * mu * radius)


def compute_analytical_reciprocity_tensor(
    time_s: np.ndarray, *, n_quad_pts: int, n_seg: int, time_refinement: int
) -> np.ndarray:
    """Compute the (nt, 3, 3) reciprocity-transposed displacement tensor once."""
    output_dt = float(time_s[1] - time_s[0])
    fine_dt = output_dt / time_refinement
    fine_time = np.arange((len(time_s) - 1) * time_refinement + 1, dtype=np.float64) * fine_dt

    # Reciprocity: put source at buried B, receiver at free-surface A, then transpose directly.
    g_step_ab = reference.compute_step_response(
        VP_M_S,
        VS_M_S,
        DENSITY_KG_M3,
        RECEIVER_B,
        SOURCE_A,
        fine_time,
        n_quad_pts=n_quad_pts,
        n_seg=n_seg,
        integrate_segments=integrate_batched_general,
    )
    g_step_ba = np.swapaxes(g_step_ab, 1, 2)
    impulse = reference.impulse_response_from_step(g_step_ba, fine_dt)
    stf_fine = ricker_wavelet(fine_time, f0_hz=2.0, t0_s=0.75, amplitude_n=1.0)
    disp_tensor = fftconvolve(impulse, stf_fine[:, None, None], mode="full", axes=0)
    return disp_tensor[: len(fine_time) : time_refinement] * fine_dt


def compute_analytical_reciprocity_displacement(
    time_s: np.ndarray,
    force_vector: np.ndarray,
    *,
    n_quad_pts: int,
    n_seg: int,
    time_refinement: int,
) -> np.ndarray:
    disp_tensor = compute_analytical_reciprocity_tensor(
        time_s, n_quad_pts=n_quad_pts, n_seg=n_seg, time_refinement=time_refinement
    )
    return np.einsum("tij,j->ti", disp_tensor, force_vector)


def project_rtz(disp_xyz: np.ndarray) -> np.ndarray:
    return np.column_stack([disp_xyz @ E_RADIAL, disp_xyz @ E_TRANSVERSE, disp_xyz @ E_VERTICAL])


def verify_vectorized_integrator() -> float:
    max_diff = 0.0
    for sample_time in (0.45, 0.70, 0.90, 1.25):
        ref_val = reference.compute_step_response(
            VP_M_S,
            VS_M_S,
            DENSITY_KG_M3,
            RECEIVER_B,
            SOURCE_A,
            np.array([sample_time]),
            n_quad_pts=14,
            n_seg=24,
        )
        vec_val = reference.compute_step_response(
            VP_M_S,
            VS_M_S,
            DENSITY_KG_M3,
            RECEIVER_B,
            SOURCE_A,
            np.array([sample_time]),
            n_quad_pts=14,
            n_seg=24,
            integrate_segments=integrate_batched_general,
        )
        diff = float(np.max(np.abs(vec_val - ref_val)) / max(np.max(np.abs(ref_val)), 1.0e-300))
        max_diff = max(max_diff, diff)
    if max_diff >= 1.0e-12:
        raise RuntimeError(f"Vectorized integrator mismatch: {max_diff}")
    return max_diff


def earliest_boundary_reflection_s() -> float:
    # Check image sources of A=(0,0,0) across x=±6000, y=±6000, z=6000
    images = [
        np.array([12000.0, 0.0, 0.0]),
        np.array([-12000.0, 0.0, 0.0]),
        np.array([0.0, 12000.0, 0.0]),
        np.array([0.0, -12000.0, 0.0]),
        np.array([0.0, 0.0, 12000.0]),
    ]
    return min(float(np.linalg.norm(RECEIVER_B - img) / VP_M_S) for img in images)


def run_case(n_ranks: int, work_root: Path | None = None) -> int:
    bin_dir = Path(os.environ.get("SEM_BIN_DIR", PROJECT_ROOT / "bin-fp64"))
    solver_bin = bin_dir / "sem_solver_elastic_mpi"
    if not solver_bin.is_file():
        raise FileNotFoundError(f"Solver binary not found: {solver_bin}")

    vec_diff = verify_vectorized_integrator()
    earliest_refl_s = earliest_boundary_reflection_s()
    if earliest_refl_s <= 2.0:
        raise RuntimeError(f"Reflection arrives too early: {earliest_refl_s:.4f} s")

    polynomial_order = 4
    ngll = polynomial_order + 1
    h_m = 250.0
    x_edges = np.linspace(-6000.0, 6000.0, 49)
    y_edges = np.linspace(-6000.0, 6000.0, 49)
    z_edges = np.linspace(0.0, 6000.0, 25)
    nx_elements, ny_elements, nz_elements = 48, 48, 24

    solver_dt = 0.002
    duration_s = 2.0
    nsteps = round(duration_s / solver_dt) + 1  # 1001 samples: 0..2.0 s
    time_s = np.arange(nsteps, dtype=np.float64) * solver_dt
    stf_values = ricker_wavelet(time_s, f0_hz=2.0, t0_s=0.75, amplitude_n=1.0)

    print("=== Group 5 Strict Free-Surface Point Force & Buried Receiver Lamb ===")
    print(
        f"  domain=[-6,6]x[-6,6]x[0,6] km, h={h_m} m ({nx_elements}x{ny_elements}x{nz_elements}), "
        f"solver_dt={solver_dt} s, earliest_reflection={earliest_refl_s:.4f} s, "
        f"vec_vs_scalar_diff={vec_diff:.3e}"
    )

    # Analytical reference + quadrature/time refinement check
    # Compute the 3x3 reciprocity-transposed Green tensor ONCE per refinement level.
    ref_levels = [(32, 400, 2), (48, 800, 4), (48, 800, 8), (48, 1600, 8)]
    prev_vert = None
    prev_rad = None
    ref_vert_fine = None
    ref_rad_fine = None
    converged = False
    for n_q, n_s, t_ref in ref_levels:
        disp_tensor = compute_analytical_reciprocity_tensor(
            time_s, n_quad_pts=n_q, n_seg=n_s, time_refinement=t_ref
        )
        cur_vert = project_rtz(np.einsum("tij,j->ti", disp_tensor, E_VERTICAL))
        cur_rad = project_rtz(np.einsum("tij,j->ti", disp_tensor, E_RADIAL))
        if prev_vert is not None and prev_rad is not None:
            qchange_vert = float(np.linalg.norm(cur_vert - prev_vert) / np.linalg.norm(cur_vert))
            qchange_rad = float(np.linalg.norm(cur_rad - prev_rad) / np.linalg.norm(cur_rad))
            print(
                f"  reference refinement -> ({n_q}x{n_s}xt{t_ref}): "
                f"vertical={qchange_vert:.4e} radial={qchange_rad:.4e} (limit 2.0e-3)",
                flush=True,
            )
            if qchange_vert <= 2.0e-3 and qchange_rad <= 2.0e-3:
                ref_vert_fine = cur_vert
                ref_rad_fine = cur_rad
                converged = True
                break
        else:
            print(f"  reference baseline ({n_q}x{n_s}xt{t_ref}) computed", flush=True)
        prev_vert = cur_vert
        prev_rad = cur_rad
    if not converged or ref_vert_fine is None or ref_rad_fine is None:
        raise RuntimeError("Analytical Lamb reference did not converge")

    cleanup = False
    if work_root is None:
        tmp_parent = PROJECT_ROOT / "tmp"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        work_root = Path(tempfile.mkdtemp(dir=tmp_parent, prefix="surface_lamb_"))
        cleanup = True

    try:
        mesh = create_rectilinear_hex_mesh(x_edges, y_edges, z_edges)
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
        shape = (topology.n_cell, ngll, ngll, ngll)
        shear_pa = DENSITY_KG_M3 * VS_M_S**2
        lambda_pa = DENSITY_KG_M3 * (VP_M_S**2 - 2.0 * VS_M_S**2)
        fields = {
            "coords": coords,
            "dxi_dx": dxi_dx,
            "jacobian": jacobian,
            "mass": geom_mass * DENSITY_KG_M3,
            "vp": np.full(shape, VP_M_S, dtype=np.float64),
            "vs": np.full(shape, VS_M_S, dtype=np.float64),
            "density": np.full(shape, DENSITY_KG_M3, dtype=np.float64),
            "lambda": np.full(shape, lambda_pa, dtype=np.float64),
            "mu": np.full(shape, shear_pa, dtype=np.float64),
            "damping": np.zeros(shape, dtype=np.float64),
            "is_pml": np.zeros(topology.n_cell, dtype=np.bool_),
        }
        # Tag z = 0 free surface (tag = 1). All other faces free (no absorbing layers).
        boundary_tag = np.zeros(topology.n_surface, dtype=np.int64)
        s2e = topology.surface_to_edge
        e2v = topology.edge_to_vertex
        v2c = topology.vertex_to_coord
        for surf_idx in range(topology.n_surface):
            vertex_ids = set()
            for signed_eid in s2e[surf_idx]:
                abs_eid = abs(int(signed_eid)) - 1
                vertex_ids.add(int(e2v[abs_eid, 0]) - 1)
                vertex_ids.add(int(e2v[abs_eid, 1]) - 1)
            if abs(np.mean([v2c[vidx, 2] for vidx in vertex_ids])) <= 1.0e-8:
                boundary_tag[surf_idx] = 1

        domain_bounds = {
            "xmin": -6000.0,
            "xmax": 6000.0,
            "ymin": -6000.0,
            "ymax": 6000.0,
            "zmin": 0.0,
            "zmax": 6000.0,
        }

        # Strict surface mode (source_z == zmin == 0.0 -> 4 elements sharing (0,0,0)).
        src_loc = locate_source(
            topology, SOURCE_A, coords, boundary_tag, polynomial_order, is_pml=fields["is_pml"]
        )
        if src_loc["mode"] != "surface" or src_loc["n_src_cell"] != 4:
            raise RuntimeError(f"Unexpected strict surface source location: {src_loc}")
        sta_loc = locate_stations(
            [{"name": "STA_B", "x_m": RECEIVER_B[0], "y_m": RECEIVER_B[1], "z_m": RECEIVER_B[2]}],
            coords,
            fields["vp"],
            fields["vs"],
            fields["density"],
            polynomial_order,
            is_pml=fields["is_pml"],
        )

        # Partition across z slabs or x slabs for parallel CPU MPI execution.
        cell_ix = np.arange(topology.n_cell) % nx_elements
        if n_ranks == 1:
            element_to_rank = np.zeros(topology.n_cell, dtype=np.int32)
        else:
            element_to_rank = np.minimum((cell_ix * n_ranks) // nx_elements, n_ranks - 1).astype(
                np.int32
            )

        part_dir = work_root / "partitions"
        part_dir.mkdir(parents=True, exist_ok=True)
        global_c2g, _ = compute_global_cell2global_node(topology, ngll)
        per_rank = compute_per_rank(topology, ngll, element_to_rank, global_c2g)
        if not np.all(fields["damping"] == 0.0):
            raise RuntimeError("Non-zero legacy damping detected in surface-lamb partition")
        for rank in range(n_ranks):
            rk = per_rank[rank]
            local_ids = np.asarray(rk["local_cell_ids"], dtype=np.int64)
            n_local = len(local_ids)
            with h5py.File(part_dir / f"partition_{rank}.h5", "w") as h5file:
                felem = h5file.create_group("field/cell")
                for key in (
                    "coords",
                    "dxi_dx",
                    "jacobian",
                    "mass",
                    "vp",
                    "vs",
                    "density",
                    "lambda",
                    "mu",
                    "damping",
                ):
                    felem.create_dataset(key, data=fields[key][local_ids], compression=None)
                felem.create_dataset(
                    "is_pml", data=fields["is_pml"][local_ids].astype(np.int8), compression=None
                )
                felem.create_dataset(
                    "local_cell2rank_node",
                    data=rk["local_cell2rank_node"][:n_local].ravel().astype(np.int32),
                    compression=None,
                )
                felem.create_dataset(
                    "local_cell2global_node",
                    data=rk["local_cell2global_node"][:n_local].ravel().astype(np.int32),
                    compression=None,
                )
                felem.attrs["n_rank_node"] = int(rk["n_rank_node"])
                h5file.create_group("field/surface").create_dataset(
                    "boundary_tag", data=boundary_tag, compression=None
                )
                pgrp = h5file.create_group("partition")
                pgrp.attrs["n_ranks"] = n_ranks
                pgrp.create_dataset(
                    "element_to_rank", data=element_to_rank.astype(np.int32), compression=None
                )
                pgrp.create_dataset("local_cell_ids", data=local_ids, compression=None)
                pgrp.create_dataset(
                    "ghost_cell_ids",
                    data=np.asarray(rk["ghost_cell_ids"], dtype=np.int64),
                    compression=None,
                )
                pgrp.create_dataset(
                    "ghost_owners",
                    data=np.asarray(rk["ghost_owners"], dtype=np.int32),
                    compression=None,
                )
                if rk["exchange"]:
                    egrp = pgrp.create_group("exchange")
                    for neighbor, dof_dict in rk["exchange"].items():
                        ngrp = egrp.create_group(f"neighbor_{neighbor}")
                        ngrp.create_dataset(
                            "send_dof",
                            data=np.asarray(dof_dict["send_dof"], dtype=np.int32),
                            compression=None,
                        )
                        ngrp.create_dataset(
                            "recv_dof",
                            data=np.asarray(dof_dict["recv_dof"], dtype=np.int32),
                            compression=None,
                        )

        all_passed = True
        for label, force_vec, ref_rtz in (
            ("vertical_Fz", E_VERTICAL, ref_vert_fine),
            ("radial_Fr", E_RADIAL, ref_rad_fine),
        ):
            config_path = work_root / f"config_{label}.h5"
            out_dir = work_root / f"out_{label}"
            out_dir.mkdir(parents=True, exist_ok=True)
            cfg_obj = SimpleNamespace(
                title=f"surface_lamb_{label}",
                polynomial_order=polynomial_order,
                cfl_safety=0.5,
                storage_limit_gb=1.0,
                nx_elements=nx_elements,
                ny_elements=ny_elements,
                nz_elements=nz_elements,
                pml_thickness={},
                n_ranks=n_ranks,
                log_stride=250,
                restart_dt_s=0.0,
                source_force_vector=force_vec.tolist(),
                source_force_amplitude_n=1.0,
                snapshot_precision="float64",
                wavefield_output={"enabled": False},
                station_output={
                    "enabled": True,
                    "fields": ["displacement"],
                    "dt_s": solver_dt,
                    "precision": "float64",
                    "stations": [
                        {
                            "name": "STA_B",
                            "x_m": float(RECEIVER_B[0]),
                            "y_m": float(RECEIVER_B[1]),
                            "z_m": float(RECEIVER_B[2]),
                        }
                    ],
                },
            )
            write_config(
                str(config_path),
                cfg_obj,
                domain_bounds,
                time_s,
                stf_values,
                SOURCE_A,
                src_loc,
                solver_dt=solver_dt,
                snapshot_stride=1,
                wavefield_stride=0,
                station_stride=1,
                station_loc_result=sta_loc,
                nsteps=nsteps,
            )
            cmd = [
                str(solver_bin),
                "--config",
                str(config_path),
                "--partitions-dir",
                str(part_dir),
                "--output-dir",
                str(out_dir),
            ]
            if n_ranks > 1:
                cmd = ["mpirun", "-np", str(n_ranks)] + cmd
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            sta_data = load_station_output(out_dir)
            sem_xyz = np.asarray(sta_data["displacement"], dtype=np.float64)[:, 0, :]
            sem_rtz = project_rtz(sem_xyz)
            if not np.all(np.isfinite(sem_rtz)):
                raise RuntimeError("Non-finite station displacement in surface-lamb")

            primary_peak = float(max(np.max(np.abs(ref_rtz[:, 0])), np.max(np.abs(ref_rtz[:, 2]))))
            transverse_ratio = float(np.max(np.abs(sem_rtz[:, 1])) / primary_peak)
            print(f"  -- {label} (src_cells={src_loc['n_src_cell']}, n_ranks={n_ranks}) --")
            for comp_idx, comp_name in ((0, "R"), (2, "Z")):
                cand = sem_rtz[:, comp_idx]
                ref_c = ref_rtz[:, comp_idx]
                corr = float(np.corrcoef(cand, ref_c)[0, 1])
                rel_l2 = float(np.linalg.norm(cand - ref_c) / np.linalg.norm(ref_c))
                max_idx = int(np.argmax(np.abs(cand - ref_c)))
                ok = corr >= 0.99 and rel_l2 <= 0.05
                all_passed = all_passed and ok
                print(
                    f"    {'PASS' if ok else 'FAIL'} {comp_name}: corr={corr:.6f} (>=0.99) "
                    f"rel_l2={rel_l2:.4e} (<=0.05) max_diff_step={max_idx} (t={time_s[max_idx]:.3f} s)"
                )
            ok_t = transverse_ratio <= 1.0e-3
            all_passed = all_passed and ok_t
            print(
                f"    {'PASS' if ok_t else 'FAIL'} T_leakage_peak/primary_peak="
                f"{transverse_ratio:.4e} (<=1.0e-3)"
            )

        print(f"  verdict={'PASS' if all_passed else 'FAIL'}")
        return 0 if all_passed else 1
    finally:
        if cleanup and work_root.exists():
            shutil.rmtree(work_root)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.backend not in ("cpu", "auto"):
        raise ValueError("Group 5 verification runs on FP64 CPU MPI")
    return run_case(args.ranks, args.work_dir)


if __name__ == "__main__":
    raise SystemExit(main())
