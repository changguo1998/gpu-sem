"""Station-only CUDA input for elastic geometry verification."""

import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from examples._shared.sem_output import load_station_output
from preprocess.config_writer import write_config
from preprocess.partition import compute_global_cell2global_node
from preprocess.source_locator import locate_source
from preprocess.station_locator import locate_stations
from preprocess.topology_reader import read_topology
from tools.gmsh_to_hdf5 import extract_topology, write_topology

from .geometry import canyon, receivers, sphere, tilted

ROOT = Path(__file__).resolve().parents[2]


def pulse(delay, frequency=1):
    phase = np.pi * frequency * delay
    squared = phase**2
    amplitude = np.exp(-squared)
    return (
        (1 - 2 * squared) * amplitude,
        (4 * squared - 6) * phase * amplitude * np.pi * frequency,
        (-8 * squared**2 + 24 * squared - 6) * amplitude * (np.pi * frequency) ** 2,
    )


def initial(kind, mode, points):
    if kind == "sphere":
        speed = 4000 if mode == "P" else 2500
        values = pulse(-(points[:, 2] + 7000) / speed)
    else:
        angle = np.deg2rad(mode)
        values = sum(
            np.array(
                pulse(
                    -2
                    - (points[:, 0] * np.sin(angle) + sign * points[:, 2] * np.cos(angle)) / 2500
                )
            )
            for sign in (-1, 1)
        )
    for values_component in values:
        field = np.zeros_like(points)
        field[:, 2 if mode == "P" else 0 if mode == "S" else 1] = values_component * 1e-6
        yield field


def numbering(topology, coords, kind):
    ids, count = compute_global_cell2global_node(topology, 5)
    points = np.empty((count, 3))
    points[ids] = coords
    for start in range(0, len(ids), 5000):
        section = slice(start, start + 5000)
        assert np.max(np.abs(points[ids[section]] - coords[section])) < 1e-7
    # Only connect periodic planes after testing the actual shared nodes.
    for axis in {"sphere": [0, 1], "canyon": [1], "tilted": []}[kind]:
        component = points[:, axis]
        sides = []
        for edge in (component.min(), component.max()):
            indices = np.flatnonzero(abs(component - edge) < 1e-7)
            tangent = np.delete(points[indices], axis, axis=1).round(7)
            order = np.lexsort(tangent.T)
            sides.append((indices[order], tangent[order]))
        np.testing.assert_array_equal(sides[0][1], sides[1][1])
        mapping = np.arange(len(points), dtype=np.int32)
        mapping[sides[1][0]] = sides[0][0]
        keep = np.ones(len(points), bool)
        keep[sides[1][0]] = False
        ids = (np.cumsum(keep, dtype=np.int32) - 1)[mapping][ids]
        points = points[keep]
    return ids, points


def partition(directory, kind, count, control, mode):
    mask = None
    force = np.array([0.0, 0.0, 1.0])
    if kind == "tilted":
        mesh, rotation = tilted(count)
        stations = (
            np.array([[1000, 750, 500], [800, 600, 0], [1200, 900, 0], [1600, 1200, 0]])
            @ rotation.T
        )
        force = rotation @ (force if mode == "normal" else np.array([0.8, 0.6, 0]))
    else:
        stations = receivers(kind)
        if kind == "sphere":
            mesh, mask = sphere(count)
        else:
            mesh = canyon(count, control)
    model = directory / "model.h5"
    write_topology(model, extract_topology(mesh))
    topology = read_topology(model)
    subprocess.run(
        [ROOT / "bin/sem_preprocess", "stage1", model, "--N", "4", "--cfl-safety", "0.45"],
        check=True,
        cwd=directory,
    )
    # Supply one-sided properties from the conforming mesh blocks.
    with (
        h5py.File(model) as data,
        h5py.File(directory / "partitions/partition_0.h5", "w") as target,
    ):
        geometry = data["field/element"]
        coords = geometry["coords"][:]
        ids, points = numbering(topology, coords, kind)
        shape = ids.shape
        density = np.full(shape, 2500.0)
        primary = np.full(shape, 4000.0)
        shear = np.full(shape, 2300.0 if kind == "tilted" else 2500.0)
        if mask is not None and not control:
            density[mask], primary[mask], shear[mask] = 2200, 3000, 1800
        group = target.create_group("field/cell")
        group.attrs["n_rank_node"] = len(points)
        target.create_group("partition/exchange")
        target.create_dataset(
            "partition/local_cell_ids", data=np.arange(len(ids)), compression=None
        )
        assert geometry["jacobian"][:].min() > 0
        for name in ("coords", "jacobian", "dxi_dx"):
            data.copy(geometry[name], group, name=name)
        for name, values in dict(
            mass=geometry["mass"][:] * density,
            density=density,
            vp=primary,
            vs=shear,
            mu=density * shear**2,
            damping=np.zeros(shape),
            local_cell2rank_node=ids,
            local_cell2global_node=ids,
        ).items():
            group.create_dataset(name, data=values, compression=None)
        group.create_dataset(
            "lambda", data=density * (primary**2 - 2 * shear**2), compression=None
        )
    # Locate in physical coordinates, including all sides of shared faces.
    specs = [
        dict(name=f"STA{index}", x_m=pos[0], y_m=pos[1], z_m=pos[2])
        for index, pos in enumerate(stations)
    ]
    locations = locate_stations(specs, coords, primary, shear, density, 4)
    source = None
    if kind == "tilted":
        tags = np.zeros(topology.n_surface, dtype=int)
        tags[np.abs(topology.cell_to_surface[: 48 * 48, 0]) - 1] = 1
        source = locate_source(topology, np.zeros(3), coords, tags, 4)
        assert source["n_src_cell"] == 4
    bounds = {
        axis + suffix: func(coords[..., index])
        for index, axis in enumerate("xyz")
        for suffix, func in [("min", np.min), ("max", np.max)]
    }
    return points, force, source, specs, locations, bounds


def solve(
    output,
    kind,
    count,
    mode,
    control=False,
    half=False,
    steps=None,
    precision="bin",
    *,
    material=None,
):
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as temporary:
        directory = Path(temporary)
        for folder in ("partitions", "output", "log"):
            (directory / folder).mkdir()
        points, force, source, specs, locations, bounds = partition(
            directory, kind, count, control, mode
        )
        if material:
            initialize = material(directory / "partitions/partition_0.h5", kind, mode, points)
        solver_dt = (0.002 if kind == "tilted" else 0.0004) / (2 if half else 1)
        duration = {"tilted": 2, "sphere": 5.5, "canyon": 5}[kind]
        times = np.arange((steps or round(duration / solver_dt)) + 1) * solver_dt
        fields = ["displacement"] + {
            "tilted": ["stress"],
            "sphere": ["rotation", "divergence"],
            "canyon": [],
        }[kind]
        config = SimpleNamespace(
            title=kind,
            polynomial_order=4,
            cfl_safety=0.45,
            storage_limit_gb=1.0,
            n_ranks=1,
            log_stride=50 if steps else 1000,
            restart_dt_s=0.0,
            source_force_vector=force.tolist(),
            source_force_amplitude_n=1.0,
            snapshot_precision="float64",
            wavefield_output={"enabled": False},
            station_output=dict(
                enabled=True, fields=fields, dt_s=0.002, precision="float64", stations=specs
            ),
        )
        write_config(
            str(directory / "config.h5"),
            config,
            bounds,
            times,
            pulse(times - 0.75, 2)[0] if source else np.zeros_like(times),
            np.zeros(3),
            source,
            solver_dt=solver_dt,
            snapshot_stride=len(times) - 1,
            nsteps=len(times),
            wavefield_stride=0,
            station_stride=round(0.002 / solver_dt),
            station_loc_result=locations,
        )
        print(
            kind,
            count,
            mode,
            "nodes",
            len(points),
            "prepare_s",
            time.monotonic() - start,
            "bytes",
            sum(path.stat().st_size for path in directory.rglob("*.h5")),
            flush=True,
        )
        # Transfer analytical initial conditions without checkpoint files.
        binary = ROOT / precision
        launch = time.monotonic()
        with (output / "solver.log").open("w") as log:
            if source:
                subprocess.run(
                    [
                        binary
                        / (
                            "sem_solver_viscoelastic_cuda"
                            if material
                            else "sem_solver_elastic_cuda"
                        )
                    ],
                    cwd=directory,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            else:
                parent, child = socket.socketpair()
                with (
                    parent,
                    child,
                    subprocess.Popen(
                        [
                            binary
                            / ("sem_interface_cuda" if material else "sem_elastic_packet_cuda"),
                            str(child.fileno()),
                            "--stations-only",
                        ],
                        cwd=directory,
                        pass_fds=(child.fileno(),),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    ) as process,
                ):
                    child.close()
                    for values in initialize() if material else initial(kind, mode, points):
                        parent.sendall(values)
                    parent.shutdown(socket.SHUT_WR)
                    if process.wait():
                        raise RuntimeError("Packet failed")
        print("solver_s", time.monotonic() - launch, flush=True)
        assert [path.name for path in (directory / "output").iterdir()] == ["stations.h5"]
        shutil.copy(directory / "output/stations.h5", output)
        result = load_station_output(output)
        for name in fields:
            assert result[name].dtype == np.float64 and np.all(np.isfinite(result[name]))
        return result
