"""Build a uniform periodic cube and run the elastic solver."""

import argparse
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np

from preprocess.gll_geometry import gll_quadrature_points, gll_weights


def options():
    lines = subprocess.check_output(["./parameters"], text=True).splitlines()
    length, order, duration, vp, vs, density = map(float, lines[0].split())
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", choices=["P", "S"], default="P")
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--elements", type=int, default=int(lines[3].split()[0]))
    parser.add_argument("--dt", type=float, default=float(lines[4].split()[0]))
    parser.add_argument("--duration", type=float, default=duration)
    parser.add_argument("--output-dt", type=float)
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.ranks <= args.elements or (args.backend == "cuda" and args.ranks != 1):
        parser.error("Use at most one CPU rank per x slab or a single CUDA rank")
    mode, axis, amplitude = lines[1 if args.wave == "P" else 2].split()
    args.mode, args.axis, args.amplitude = int(mode), axis, float(amplitude)
    args.length, args.order = length, int(order)
    args.vp, args.vs, args.density = vp, vs, density
    return args


def timing(args, points):
    if args.elements < 1 or args.elements * args.order <= 2 * abs(args.mode):
        raise ValueError("Insufficient spatial sampling")
    limit = 0.5 * np.min(np.diff(points)) * args.length / (2 * args.elements * args.vp)
    if not 0 < args.dt <= limit:
        raise ValueError(f"Invalid step, CFL limit {limit} s")
    intervals = args.duration / args.dt
    stride = intervals if args.output_dt is None else args.output_dt / args.dt
    for count in (intervals, stride):
        if not np.isfinite(count) or count < 1 or abs(count - round(count)) > 1e-8:
            raise ValueError("Duration and output interval must be positive multiples of dt")
    if round(intervals) % round(stride):
        raise ValueError("Output interval must divide duration")
    return round(intervals), round(stride)


def write_config(args, intervals, stride):
    with h5py.File("config.h5", "x") as config:
        simulation = config.create_group("simulation")
        simulation.attrs.update(
            title="Periodic plane wave",
            polynomial_order=args.order,
            periodic_mode=args.mode,
            periodic_length_m=args.length,
            periodic_component="xyz".index(args.axis),
            periodic_amplitude_m=args.amplitude,
            periodic_ranks=args.ranks,
            solver_dt=args.dt,
            nsteps=intervals + 1,
            snapshot_stride=stride,
            output_dt_s=stride * args.dt,
            log_stride=stride,
            snapshot_precision="float64",
            cfl_safety=0.5,
            nx_elements=args.elements,
            ny_elements=args.elements,
            nz_elements=args.elements,
        )
        for axis in "xy":
            simulation.create_dataset(
                f"tile{axis}_elements", data=[args.elements], compression=None
            )
        output_grp = config.create_group("output")
        wf_grp = output_grp.create_group("wavefield")
        wf_grp.attrs.update(
            enabled=1,
            dt_s=stride * args.dt,
            stride=stride,
            precision="float64",
            include_pml=1,
            fields="displacement,velocity,acceleration",
        )
        domain = config.create_group("domain")
        for axis in "xyz":
            domain.attrs[axis + "min"] = 0.0
            domain.attrs[axis + "max"] = args.length


def write_partition(args, points, rank, cells):
    count = args.elements
    half_width = args.length / (2 * count)
    weights = gll_weights(points, args.order)
    mass = args.density * half_width**3 * np.einsum("i,j,k->ijk", weights, weights, weights)
    shape = (len(cells),) + mass.shape
    with h5py.File(f"partitions/partition_{rank}.h5", "x") as output:
        partition = output.create_group("partition")
        partition.create_dataset("local_cell_ids", data=cells, compression=None)
        exchange = partition.create_group("exchange")
        field = output.create_group("field/cell")
        shear = args.density * args.vs**2
        for name, value in {
            "mass": mass,
            "jacobian": half_width**3,
            "density": args.density,
            "vp": args.vp,
            "vs": args.vs,
            "mu": shear,
            "lambda": args.density * args.vp**2 - 2 * shear,
            "damping": 0.0,
        }.items():
            field.create_dataset(name, data=np.broadcast_to(value, shape), compression=None)
        field.create_dataset(
            "dxi_dx",
            data=np.broadcast_to(np.eye(3) / half_width, shape + (3, 3)),
            compression=None,
        )

        # Keep physical coordinates distinct, wrapping only integer node indices.
        width = count * args.order
        indices = np.indices(mass.shape).reshape(3, -1).T
        origins = np.array(np.unravel_index(cells, (count,) * 3)).T[:, None, :]
        coords = (2 * origins + (points[indices] + 1)) * half_width
        field.create_dataset("coords", data=coords.reshape(shape + (3,)), compression=None)
        wrapped = (origins * args.order + indices) % width
        nodes = np.ravel_multi_index(np.moveaxis(wrapped, -1, 0), (width,) * 3).astype(np.int32)
        field.create_dataset("local_cell2global_node", data=nodes, compression=None)
        global_ids, local = np.unique(nodes, return_inverse=True)
        field.create_dataset(
            "local_cell2rank_node",
            data=local.reshape(nodes.shape).astype(np.int32),
            compression=None,
        )
        field.attrs["n_rank_node"] = len(global_ids)
        if args.ranks > 1:
            write_exchange(exchange, global_ids, rank, args.ranks, width, cells, count, args.order)


def write_exchange(exchange, global_ids, rank, ranks, width, cells, count, order):
    # Both faces share a neighbor for two ranks. Pack both in global order.
    first = cells[0] // count**2 * order
    last = ((cells[-1] // count**2 + 1) * order) % width
    planes = global_ids // width**2
    neighbors = {}
    for offset, plane in ((-1, first), (1, last)):
        neighbors.setdefault((rank + offset) % ranks, []).append(plane)
    for neighbor, shared in neighbors.items():
        group = exchange.create_group(f"neighbor_{neighbor}")
        local = np.flatnonzero(np.isin(planes, shared))
        dofs = (3 * local[:, None] + np.arange(3)).ravel().astype(np.int32)
        for name in ("send_dof", "recv_dof"):
            group.create_dataset(name, data=dofs, compression=None)


def main():
    args = options()
    points = gll_quadrature_points(args.order)
    intervals, stride = timing(args, points)
    executable = "gf_solver_elastic_cuda" if args.backend == "cuda" else "gf_solver_elastic_mpi"
    launcher = ["mpirun", "-n", str(args.ranks)] if args.ranks > 1 else []
    default_dir = Path(__file__).resolve().parents[3] / "bin-debug"
    executable = Path(os.environ.get("GF_BIN_DIR", default_dir)) / executable
    if not executable.is_absolute() or not executable.is_file():
        raise FileNotFoundError(
            f"Build the DEBUG solver or set an absolute GF_BIN_DIR: {executable}"
        )
    write_config(args, intervals, stride)
    Path("partitions").mkdir()
    slabs = np.array_split(np.arange(args.elements), args.ranks)
    for rank, slab in enumerate(slabs):
        cells = np.arange(slab[0] * args.elements**2, (slab[-1] + 1) * args.elements**2)
        write_partition(args, points, rank, cells)
    subprocess.run([*launcher, executable, "--output-dir", "output"], check=True)


if __name__ == "__main__":
    main()
