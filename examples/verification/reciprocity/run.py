#!/usr/bin/env python3
"""Group 3: Full forward source-receiver reciprocity verification on an 8^3 free-boundary mesh.

Domain: [0, 800]^3 m, 8x8x8 regular cells (h = 100 m), order 4 (NGLL = 5), all 6 faces free,
        zero legacy damping, no C-PML, no attenuation.
Points: A = (137, 241, 363) m, B = (573, 458, 219) m.
Source: 5 Hz Ricker wavelet, t0 = 0.3 s, unit amplitude 1.0 N, 0..1.0 s (solver_dt = 0.0005 s).
Runs 6 forward simulations per rank count (1 and 2 MPI ranks) reusing model.h5 and partitions/.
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.mesh_gen import create_regular_hex_mesh  # noqa: E402
from examples._shared.sem_output import load_station_output  # noqa: E402
from preprocess.config_writer import write_config  # noqa: E402
from preprocess.gll_geometry import compute_gll_geometry  # noqa: E402
from preprocess.partition import compute_global_cell2global_node, compute_per_rank  # noqa: E402
from preprocess.source_locator import locate_source  # noqa: E402
from preprocess.station_locator import locate_stations  # noqa: E402
from preprocess.topology_reader import TopologyData  # noqa: E402
from tools.gmsh_to_hdf5 import extract_topology, write_topology  # noqa: E402

POINT_A = np.array([137.0, 241.0, 363.0], dtype=np.float64)
POINT_B = np.array([573.0, 458.0, 219.0], dtype=np.float64)
RECIPROCITY_TOL = 1.0e-8
RANK_CONSISTENCY_TOL = 1.0e-11
NEAR_ZERO_REL_FLOOR = 1.0e-3


def evaluate_reciprocity_tensor(
    mat_ba: np.ndarray,
    mat_ab: np.ndarray,
    *,
    tol: float = RECIPROCITY_TOL,
    near_zero_rel_floor: float = NEAR_ZERO_REL_FLOOR,
) -> dict[str, object]:
    """Evaluate global and per-component reciprocity with near-zero guarding."""
    if mat_ba.shape != mat_ab.shape or mat_ba.ndim != 3 or mat_ba.shape[1:] != (3, 3):
        raise ValueError(f"Invalid reciprocity tensor shapes: {mat_ba.shape} vs {mat_ab.shape}")
    if not np.all(np.isfinite(mat_ba)) or not np.all(np.isfinite(mat_ab)):
        raise ValueError("Non-finite values in reciprocity tensors")

    ba_norms = np.array(
        [[float(np.linalg.norm(mat_ba[:, row, col])) for col in range(3)] for row in range(3)],
        dtype=np.float64,
    )
    ab_norms = np.array(
        [[float(np.linalg.norm(mat_ab[:, col, row])) for col in range(3)] for row in range(3)],
        dtype=np.float64,
    )
    pair_ref_norms = 0.5 * (ba_norms + ab_norms)
    ref_max = float(np.max(pair_ref_norms))
    min_diag = float(np.min(np.diag(pair_ref_norms)))
    if not np.isfinite(ref_max) or ref_max <= 0.0 or min_diag <= 0.0:
        raise RuntimeError("Zero or non-finite post-arrival reciprocity reference signal")

    near_zero_cutoff = near_zero_rel_floor * ref_max
    all_passed = True
    max_global_err = 0.0
    max_comp_err = 0.0
    max_pair = (0, 0)
    max_step = 0
    active_count = 0
    near_zero_count = 0
    entries: list[dict[str, object]] = []

    for row in range(3):
        for col in range(3):
            diff = mat_ba[:, row, col] - mat_ab[:, col, row]
            diff_norm = float(np.linalg.norm(diff))
            global_rel_l2 = diff_norm / ref_max
            pair_norm = float(pair_ref_norms[row, col])
            is_near_zero = pair_norm < near_zero_cutoff
            if is_near_zero:
                near_zero_count += 1
                denom = near_zero_cutoff
            else:
                active_count += 1
                denom = pair_norm
            comp_rel_l2 = diff_norm / denom
            step_idx = int(np.argmax(np.abs(diff)))
            entry_ok = (
                np.isfinite(global_rel_l2)
                and np.isfinite(comp_rel_l2)
                and global_rel_l2 <= tol
                and comp_rel_l2 <= tol
            )
            all_passed = all_passed and entry_ok
            if global_rel_l2 > max_global_err:
                max_global_err = global_rel_l2
                max_pair = (row, col)
                max_step = step_idx
            if comp_rel_l2 > max_comp_err:
                max_comp_err = comp_rel_l2
            entries.append(
                {
                    "row": row,
                    "col": col,
                    "global_rel_l2": global_rel_l2,
                    "comp_rel_l2": comp_rel_l2,
                    "pair_ref_norm": pair_norm,
                    "pair_rel_strength": pair_norm / ref_max,
                    "is_near_zero": is_near_zero,
                    "max_diff_step": step_idx,
                    "passed": entry_ok,
                }
            )

    if min_diag < near_zero_cutoff:
        all_passed = False

    return {
        "passed": all_passed,
        "ref_max": ref_max,
        "min_diag_norm": min_diag,
        "near_zero_cutoff": near_zero_cutoff,
        "active_count": active_count,
        "near_zero_count": near_zero_count,
        "max_global_err": max_global_err,
        "max_comp_err": max_comp_err,
        "max_pair": max_pair,
        "max_step": max_step,
        "entries": entries,
    }


def evaluate_rank_consistency(
    tensor_1rank_ba: np.ndarray,
    tensor_1rank_ab: np.ndarray,
    tensor_2rank_ba: np.ndarray,
    tensor_2rank_ab: np.ndarray,
    *,
    tol: float = RANK_CONSISTENCY_TOL,
    near_zero_rel_floor: float = NEAR_ZERO_REL_FLOOR,
) -> dict[str, object]:
    """Check 1-rank vs 2-rank consistency globally and per component."""
    for arr in (tensor_1rank_ba, tensor_1rank_ab, tensor_2rank_ba, tensor_2rank_ab):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values in rank-consistency comparison")
    norm_ba = float(np.linalg.norm(tensor_1rank_ba))
    norm_ab = float(np.linalg.norm(tensor_1rank_ab))
    if norm_ba <= 0.0 or norm_ab <= 0.0:
        raise RuntimeError("Zero reference tensor norm in rank-consistency check")

    ba_rel_l2 = float(np.linalg.norm(tensor_1rank_ba - tensor_2rank_ba) / norm_ba)
    ab_rel_l2 = float(np.linalg.norm(tensor_1rank_ab - tensor_2rank_ab) / norm_ab)
    max_abs_diff = float(
        max(
            np.max(np.abs(tensor_1rank_ba - tensor_2rank_ba)),
            np.max(np.abs(tensor_1rank_ab - tensor_2rank_ab)),
        )
    )
    max_comp_rel_l2 = 0.0
    max_comp_detail = ""
    for label, ref_tensor, cand_tensor in (
        ("BA", tensor_1rank_ba, tensor_2rank_ba),
        ("AB", tensor_1rank_ab, tensor_2rank_ab),
    ):
        comp_norms = np.array(
            [
                [float(np.linalg.norm(ref_tensor[:, row, col])) for col in range(3)]
                for row in range(3)
            ],
            dtype=np.float64,
        )
        cutoff = near_zero_rel_floor * float(np.max(comp_norms))
        for row in range(3):
            for col in range(3):
                diff_norm = float(
                    np.linalg.norm(ref_tensor[:, row, col] - cand_tensor[:, row, col])
                )
                denom = max(float(comp_norms[row, col]), cutoff)
                comp_err = diff_norm / denom
                if comp_err >= max_comp_rel_l2:
                    max_comp_rel_l2 = comp_err
                    max_comp_detail = f"{label}_{row}{col}"

    passed = (
        np.isfinite(ba_rel_l2)
        and np.isfinite(ab_rel_l2)
        and np.isfinite(max_comp_rel_l2)
        and ba_rel_l2 <= tol
        and ab_rel_l2 <= tol
        and max_comp_rel_l2 <= tol
    )
    return {
        "passed": passed,
        "ba_rel_l2": ba_rel_l2,
        "ab_rel_l2": ab_rel_l2,
        "max_comp_rel_l2": max_comp_rel_l2,
        "max_comp_detail": max_comp_detail,
        "max_abs_diff": max_abs_diff,
    }


def ricker_wavelet(
    time_s: np.ndarray, f0_hz: float = 5.0, t0_s: float = 0.3, amplitude_n: float = 1.0
) -> np.ndarray:
    phase = np.pi * f0_hz * (time_s - t0_s)
    return amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))


def build_free_cube(
    work_dir: Path,
    nx_elements: int = 8,
    cell_size_m: float = 100.0,
    polynomial_order: int = 4,
    density_kg_m3: float = 2500.0,
    vp_m_s: float = 4000.0,
    vs_m_s: float = 2300.0,
):
    lx_m = nx_elements * cell_size_m
    mesh = create_regular_hex_mesh(nx_elements, nx_elements, nx_elements, lx_m, lx_m, lx_m)
    topo_dict = extract_topology(mesh)
    model_path = work_dir / "model.h5"
    write_topology(str(model_path), topo_dict)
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
    ngll = polynomial_order + 1
    shape = (topology.n_cell, ngll, ngll, ngll)
    shear_pa = density_kg_m3 * vs_m_s**2
    lambda_pa = density_kg_m3 * (vp_m_s**2 - 2.0 * vs_m_s**2)
    fields = {
        "coords": coords,
        "dxi_dx": dxi_dx,
        "jacobian": jacobian,
        "mass": geom_mass * density_kg_m3,
        "vp": np.full(shape, vp_m_s, dtype=np.float64),
        "vs": np.full(shape, vs_m_s, dtype=np.float64),
        "density": np.full(shape, density_kg_m3, dtype=np.float64),
        "lambda": np.full(shape, lambda_pa, dtype=np.float64),
        "mu": np.full(shape, shear_pa, dtype=np.float64),
        "damping": np.zeros(shape, dtype=np.float64),
        "is_pml": np.zeros(topology.n_cell, dtype=np.bool_),
    }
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
        "xmin": 0.0,
        "xmax": lx_m,
        "ymin": 0.0,
        "ymax": lx_m,
        "zmin": 0.0,
        "zmax": lx_m,
    }
    return topology, fields, boundary_tag, domain_bounds


def write_partitions(
    part_dir: Path,
    topology: TopologyData,
    fields: dict[str, np.ndarray],
    boundary_tag: np.ndarray,
    ngll: int,
    element_to_rank: np.ndarray,
) -> None:
    part_dir.mkdir(parents=True, exist_ok=True)
    if not np.all(fields["damping"] == 0.0):
        raise RuntimeError("Non-zero legacy damping detected!")
    global_c2g, _ = compute_global_cell2global_node(topology, ngll)
    per_rank = compute_per_rank(topology, ngll, element_to_rank, global_c2g)
    n_ranks = int(element_to_rank.max()) + 1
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
            fsurf = h5file.create_group("field/surface")
            fsurf.create_dataset("boundary_tag", data=boundary_tag, compression=None)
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


def run_case(ranks_list: list[int], work_root: Path | None = None) -> int:
    bin_dir = Path(os.environ.get("SEM_BIN_DIR", PROJECT_ROOT / "bin-fp64"))
    solver_bin = bin_dir / "sem_solver_elastic_mpi"
    if not solver_bin.is_file():
        raise FileNotFoundError(f"Solver binary not found: {solver_bin}")

    cleanup = False
    if work_root is None:
        tmp_parent = PROJECT_ROOT / "tmp"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        work_root = Path(tempfile.mkdtemp(dir=tmp_parent, prefix="reciprocity_"))
        cleanup = True

    try:
        polynomial_order = 4
        nx_elements = 8
        solver_dt = 0.0005
        duration_s = 1.0
        nsteps = round(duration_s / solver_dt) + 1  # 2001 steps: 0.0 .. 1.0 s
        stf_t = np.arange(nsteps, dtype=np.float64) * solver_dt
        stf_values = ricker_wavelet(stf_t, f0_hz=5.0, t0_s=0.3, amplitude_n=1.0)

        topology, fields, boundary_tag, domain_bounds = build_free_cube(
            work_root,
            nx_elements=nx_elements,
            cell_size_m=100.0,
            polynomial_order=polynomial_order,
        )
        src_a = locate_source(
            topology,
            POINT_A,
            fields["coords"],
            boundary_tag,
            polynomial_order,
            is_pml=fields["is_pml"],
        )
        src_b = locate_source(
            topology,
            POINT_B,
            fields["coords"],
            boundary_tag,
            polynomial_order,
            is_pml=fields["is_pml"],
        )
        sta_a = locate_stations(
            [{"name": "STA_A", "x_m": POINT_A[0], "y_m": POINT_A[1], "z_m": POINT_A[2]}],
            fields["coords"],
            fields["vp"],
            fields["vs"],
            fields["density"],
            polynomial_order,
            is_pml=fields["is_pml"],
        )
        sta_b = locate_stations(
            [{"name": "STA_B", "x_m": POINT_B[0], "y_m": POINT_B[1], "z_m": POINT_B[2]}],
            fields["coords"],
            fields["vp"],
            fields["vs"],
            fields["density"],
            polynomial_order,
            is_pml=fields["is_pml"],
        )

        # Slab split along x = 400 m for 2 ranks (A on rank 0, B on rank 1).
        cell_ix = np.arange(topology.n_cell) % nx_elements
        e2r_map = {
            1: np.zeros(topology.n_cell, dtype=np.int32),
            2: (cell_ix >= nx_elements // 2).astype(np.int32),
        }

        all_passed = True
        saved_tensors: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        print("=== Group 3 Full Forward Source-Receiver Reciprocity ===")
        print(
            f"  mesh=8x8x8 h=100 m order=4 solver_dt={solver_dt} s nsteps={nsteps} "
            f"A={POINT_A.tolist()} B={POINT_B.tolist()} damping_max={np.max(np.abs(fields['damping']))}"
        )

        for n_ranks in ranks_list:
            part_dir = work_root / f"partitions_r{n_ranks}"
            write_partitions(part_dir, topology, fields, boundary_tag, 5, e2r_map[n_ranks])
            config_path = work_root / "config.h5"

            mat_ba = np.zeros((nsteps, 3, 3), dtype=np.float64)
            mat_ab = np.zeros((nsteps, 3, 3), dtype=np.float64)

            for src_label, src_xyz, src_loc, rec_label, rec_xyz, rec_loc, target in (
                ("A", POINT_A, src_a, "B", POINT_B, sta_b, mat_ba),
                ("B", POINT_B, src_b, "A", POINT_A, sta_a, mat_ab),
            ):
                for force_dir in range(3):
                    force_vec = [0.0, 0.0, 0.0]
                    force_vec[force_dir] = 1.0
                    cfg_obj = SimpleNamespace(
                        title=f"reciprocity_{src_label}{force_dir}_r{n_ranks}",
                        polynomial_order=polynomial_order,
                        cfl_safety=0.5,
                        storage_limit_gb=1.0,
                        nx_elements=nx_elements,
                        ny_elements=nx_elements,
                        nz_elements=nx_elements,
                        pml_thickness={},
                        n_ranks=n_ranks,
                        log_stride=nsteps,
                        restart_dt_s=0.0,
                        source_force_vector=force_vec,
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
                                    "name": f"STA_{rec_label}",
                                    "x_m": float(rec_xyz[0]),
                                    "y_m": float(rec_xyz[1]),
                                    "z_m": float(rec_xyz[2]),
                                }
                            ],
                        },
                    )
                    write_config(
                        str(config_path),
                        cfg_obj,
                        domain_bounds,
                        stf_t,
                        stf_values,
                        src_xyz,
                        src_loc,
                        solver_dt=solver_dt,
                        snapshot_stride=1,
                        wavefield_stride=0,
                        station_stride=1,
                        station_loc_result=rec_loc,
                        nsteps=nsteps,
                    )
                    out_dir = work_root / f"out_r{n_ranks}_src{src_label}_dir{force_dir}"
                    out_dir.mkdir(parents=True, exist_ok=True)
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
                    disp = np.asarray(sta_data["displacement"], dtype=np.float64)[:, 0, :]
                    if disp.shape != (nsteps, 3):
                        raise RuntimeError(f"Unexpected station displacement shape {disp.shape}")
                    if not np.all(np.isfinite(disp)):
                        raise RuntimeError("Non-finite station displacement")
                    target[:, :, force_dir] = disp

            saved_tensors[n_ranks] = (mat_ba, mat_ab)
            eval_res = evaluate_reciprocity_tensor(
                mat_ba, mat_ab, tol=RECIPROCITY_TOL, near_zero_rel_floor=NEAR_ZERO_REL_FLOOR
            )
            all_passed = all_passed and bool(eval_res["passed"])
            print(
                f"  -- n_ranks={n_ranks} ref_max_norm={eval_res['ref_max']:.6e} "
                f"min_diag_norm={eval_res['min_diag_norm']:.6e} "
                f"near_zero_cutoff={eval_res['near_zero_cutoff']:.6e} "
                f"(active={eval_res['active_count']}, near_zero={eval_res['near_zero_count']}) --"
            )
            for item in eval_res["entries"]:
                row = int(item["row"])
                col = int(item["col"])
                kind = "near-zero" if item["is_near_zero"] else "active"
                print(
                    f"    {'PASS' if item['passed'] else 'FAIL'} G_{row}{col}(B,A) vs G_{col}{row}(A,B) "
                    f"[{kind:>9}]: global_rel_l2={item['global_rel_l2']:.4e} "
                    f"comp_rel_l2={item['comp_rel_l2']:.4e} (limit {RECIPROCITY_TOL:.1e}) "
                    f"ref_norm={item['pair_ref_norm']:.4e} ({item['pair_rel_strength']:.3f}*max) "
                    f"max_diff_step={item['max_diff_step']}"
                )
            max_step = int(eval_res["max_step"])
            print(
                f"  n_ranks={n_ranks} max_pair={eval_res['max_pair']} "
                f"max_global_err={eval_res['max_global_err']:.4e} "
                f"max_comp_err={eval_res['max_comp_err']:.4e} "
                f"at step={max_step} (t={max_step * solver_dt:.4f} s)"
            )

        if 1 in saved_tensors and 2 in saved_tensors:
            rank_res = evaluate_rank_consistency(
                saved_tensors[1][0],
                saved_tensors[1][1],
                saved_tensors[2][0],
                saved_tensors[2][1],
                tol=RANK_CONSISTENCY_TOL,
                near_zero_rel_floor=NEAR_ZERO_REL_FLOOR,
            )
            all_passed = all_passed and bool(rank_res["passed"])
            print(
                f"  {'PASS' if rank_res['passed'] else 'FAIL'} 1-rank vs 2-rank consistency: "
                f"BA={rank_res['ba_rel_l2']:.4e} AB={rank_res['ab_rel_l2']:.4e} "
                f"max_comp={rank_res['max_comp_rel_l2']:.4e} ({rank_res['max_comp_detail']}) "
                f"max_abs={rank_res['max_abs_diff']:.4e} (limit {RANK_CONSISTENCY_TOL:.1e})"
            )
        elif 1 in ranks_list or 2 in ranks_list:
            raise RuntimeError(
                "Formal Group 3 reciprocity verification requires both 1 and 2 MPI ranks"
            )

        print(f"  verdict={'PASS' if all_passed else 'FAIL'}")
        return 0 if all_passed else 1
    finally:
        if cleanup and work_root.exists():
            shutil.rmtree(work_root)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.backend not in ("cpu", "auto"):
        raise ValueError("Group 3 verification runs on FP64 CPU MPI")
    return run_case(args.ranks, args.work_dir)


if __name__ == "__main__":
    raise SystemExit(main())
