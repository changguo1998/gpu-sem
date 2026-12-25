#!/usr/bin/env python3
"""Compare strain fields between CUDA and MPI-CPU elastic solver runs.

Aligns recorded strain on common GLL node coordinates at selected time
steps and reports relative L2 error and Pearson correlation.

NOTE: the CUDA (nompi) and MPI runs use DIFFERENT global node numberings
(field/cell vs partition numbering in model.h5), so alignment must use
physical coordinates, not gll_node_ids.

CUDA run:   output/record_0_{step}.h5                (single rank)
MPI run:    tmp/mpi_run/output/record_{r}_{step}.h5  (16 ranks)

Usage:
    python3 compare_solvers.py [step ...]        # default: snapshots at 4 and 7 s
"""

from __future__ import annotations

import glob
import os
import sys

import h5py
import numpy as np

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUDA_DIR = os.path.join(CASE_DIR, "output")
MPI_DIR = os.path.join(CASE_DIR, "tmp", "mpi_run", "output")

N_STRAIN_COMPONENTS = 6


def _read_record(record_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read (strain, flat_coords) from one record file using wavefield_map_{rank}.h5."""
    basename = os.path.basename(record_path)
    rank = int(basename.split("_")[1])
    output_dir = os.path.dirname(record_path)
    case_dir = os.path.dirname(output_dir)
    map_path = os.path.join(output_dir, f"wavefield_map_{rank}.h5")
    with h5py.File(record_path, "r") as record_file:
        strain = np.asarray(record_file["strain"][0], dtype=np.float64)
    with h5py.File(map_path, "r") as map_file:
        output_cell_local = np.asarray(map_file["output_cell_local"], dtype=np.int64)
        partition_start = int(map_file.attrs["source_partition_start"])
        partition_count = int(map_file.attrs["source_partition_count"])

    coord_chunks = []
    for partition_index in range(partition_start, partition_start + partition_count):
        partition_path = os.path.join(case_dir, "partitions", f"partition_{partition_index}.h5")
        if not os.path.exists(partition_path):
            partition_path = os.path.join(
                CASE_DIR, "partitions", f"partition_{partition_index}.h5"
            )
        with h5py.File(partition_path, "r") as partition:
            coord_chunks.append(np.asarray(partition["field/cell/coords"], dtype=np.float64))
    merged_coords = np.concatenate(coord_chunks, axis=0)
    flat_coords = merged_coords[output_cell_local].reshape(-1, 3)
    return strain, flat_coords


def load_strain_by_node_coords(pattern: str) -> dict[tuple, np.ndarray]:
    """Load record files and map rounded GLL node coordinates -> strain vector."""
    strain_sum: dict[tuple, np.ndarray] = {}
    strain_count: dict[tuple, int] = {}
    for record_path in sorted(glob.glob(pattern)):
        strain, flat_coords = _read_record(record_path)
        flat_strain = strain.reshape(-1, N_STRAIN_COMPONENTS)
        rounded_coords = np.round(flat_coords, 3)
        for xyz, node_strain in zip(rounded_coords, flat_strain):
            key = (xyz[0], xyz[1], xyz[2])
            if key in strain_sum:
                strain_sum[key] += node_strain
                strain_count[key] += 1
            else:
                strain_sum[key] = node_strain
                strain_count[key] = 1
    return {key: strain_sum[key] / strain_count[key] for key in strain_sum}


def compare_step(step: int) -> tuple[float, float, int]:
    """Return (rel_l2, pearson_corr, n_common_nodes) for one time step."""
    cuda_map = load_strain_by_node_coords(os.path.join(CUDA_DIR, f"record_0_{step}.h5"))
    mpi_map = load_strain_by_node_coords(os.path.join(MPI_DIR, f"record_*_{step}.h5"))

    common_ids = sorted(cuda_map.keys() & mpi_map.keys())
    if not common_ids:
        raise RuntimeError(f"step {step}: no common recorded GLL nodes")

    cuda_strain = np.array([cuda_map[i] for i in common_ids])
    mpi_strain = np.array([mpi_map[i] for i in common_ids])

    cuda_norm = np.linalg.norm(cuda_strain)
    if cuda_norm == 0.0:
        raise RuntimeError(f"step {step}: zero CUDA strain norm")

    diff = mpi_strain - cuda_strain
    try:
        rel_l2 = float(np.linalg.norm(diff) / cuda_norm)
        pearson_corr = float(np.corrcoef(cuda_strain.reshape(-1), mpi_strain.reshape(-1))[0, 1])
    except (ValueError, FloatingPointError) as exc:
        raise RuntimeError(f"step {step}: metric computation failed: {exc}") from exc
    return rel_l2, pearson_corr, len(common_ids)


def main() -> int:
    try:
        steps = [int(arg) for arg in sys.argv[1:]]
    except ValueError as exc:
        print(f"invalid step argument: {exc}", file=sys.stderr)
        return 2

    if not steps:
        with h5py.File(os.path.join(CASE_DIR, "config.h5"), "r") as config:
            simulation = config["simulation"].attrs
            stride = int(simulation["snapshot_stride"])
            interval_s = float(simulation["solver_dt"]) * stride
            steps = [round(time_s / interval_s) * stride for time_s in (4.0, 7.0)]

    print(f"{'step':>6} {'n_common':>10} {'rel_l2':>12} {'corr':>12}")
    worst_rel_l2 = 0.0
    worst_corr = 1.0
    for step in steps:
        rel_l2, pearson_corr, n_common = compare_step(step)
        worst_rel_l2 = max(worst_rel_l2, rel_l2)
        worst_corr = min(worst_corr, pearson_corr)
        print(f"{step:>6} {n_common:>10} {rel_l2:>12.6e} {pearson_corr:>12.8f}")

    passed = worst_rel_l2 < 0.01 and worst_corr > 0.999
    print()
    print(
        f"VERDICT: {'CONSISTENT' if passed else 'INCONSISTENT'} "
        f"(worst rel_l2={worst_rel_l2:.6e}, worst corr={worst_corr:.8f}; "
        f"thresholds: rel_l2<0.01, corr>0.999)"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
