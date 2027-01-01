"""Station-only production runs for P4 domain size and layered bandwidth."""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from examples._shared.sls_reference import check_material, components, green
from preprocess.gll_geometry import gll_quadrature_points

from . import broadband
from .convergence import _station_config, _write_rectilinear_topology
from .propagation import mirror_arrivals, settings
from .stability import relative
from .station_cases import ROOT, TEMPLATE, execute, prepare, solve

FORCE = np.array([0.8, 0.6, 0.0])
OFFSETS = np.array([[distance, 0.0, 0.0] for distance in (3000, 6000, 5000, 10000)])
DISTANCES = (0, 2, 4, 6, 8)
DURATION = 5.5


def point_config(extra, layers, steps):
    margin = extra + layers
    shape = np.array([20, 12, 12]) + 2 * margin
    source = np.array([4500.0, 6500.0, 6500.0]) + margin * 1000.0
    text = settings(
        shape,
        1000,
        5,
        layers,
        source,
        OFFSETS,
        steps * 0.005 if steps else DURATION,
        1.0,
        (25.0, 35.0),
        interval=0.005,
    )
    return text + "\nn_ranks=1\n", shape, source


def run_stations(directory, archive):
    print("input bytes", sum(path.stat().st_size for path in directory.rglob("*.h5")), flush=True)
    data = solve(directory, "cuda", 32)
    output = directory / "cuda-32"
    assert list(output.iterdir()) == [output / "stations.h5"]
    assert np.isfinite(data["displacement"]).all()
    archive.mkdir(parents=True, exist_ok=True)
    shutil.copy(output / "stations.h5", archive)
    shutil.copy(directory / "config.py", archive)
    return data


def point(archive, extra, layers=5, steps=None):
    text, shape, source = point_config(extra, layers, steps)
    os.environ["SEM_BIN_DIR"] = str(ROOT / "bin")
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as workspace:
        directory = Path(workspace) / "case"
        solver_dt, stride = prepare(directory, text)
        assert np.isclose(solver_dt, 0.005) and stride == 1
        with (
            h5py.File(directory / "model.h5") as model,
            h5py.File(directory / "config.h5") as config,
        ):
            times = check_material(model["field/cell"])
            signal = config["source/stf_values"][:]
            np.testing.assert_allclose([config["source"].attrs[key] for key in "xyz"], source)
        arrival = mirror_arrivals(shape, 1000, layers, source, OFFSETS, times).min()
        print("extension km", extra, "layers", layers, "first mirror s", arrival)
        if extra == 9:
            assert arrival > DURATION
        data = run_stations(directory, archive)
        np.testing.assert_allclose(data["coords"] - source, OFFSETS)
        assert len(data["time_s"]) == (steps or 1100)
        return data["displacement"], green(times, solver_dt, signal, OFFSETS, FORCE)


def compare_distance(values, expanded, theory):
    rows = []
    for i, offset in enumerate(OFFSETS):
        measured, control, analytical = [
            components(record[:, i], offset, FORCE) for record in (values, expanded, theory)
        ]
        for name, trace, direct, target in zip(
            ("vector", "longitudinal", "transverse"), measured, control, analytical
        ):
            row = (
                relative(trace, direct),
                relative(trace, target),
                np.corrcoef(trace.ravel(), target.ravel())[0, 1],
            )
            print(int(offset[0]), name, "boundary, total, correlation", *row)
            rows.append(row)
    return np.array(rows)


def qualifies(rows, limit):
    return bool(
        np.all(rows[:, 0] <= limit) and np.all(rows[:, 1] <= 0.02) and np.all(rows[:, 2] >= 0.999)
    )


def recommend(records, limit):
    return next(
        (
            extra
            for extra in DISTANCES
            if all(qualifies(records[key], limit) for key in DISTANCES if key >= extra)
        ),
        None,
    )


def distance_scan(archive):
    expanded, theory = point(archive / "expanded", 9)
    reference = compare_distance(expanded, expanded, theory)
    records = {}
    for extra in DISTANCES:
        values, _ = point(archive / f"extra-{extra}", extra)
        records[extra] = compare_distance(values, expanded, theory)
    thick, _ = point(archive / "thick", 0, 10)
    compare_distance(thick, expanded, theory)
    for limit in (0.005, 0.01, 0.02):
        print("boundary limit", limit, "minimum tested extension km", recommend(records, limit))
    assert qualifies(reference, 0.0) and recommend(records, 0.01) is not None


def layer_config(name, subdivisions, lossless, solver_dt, steps):
    horizontal, transverse, depths = broadband.axes(subdivisions)
    materials = broadband.layers(name, lossless)
    interfaces = np.cumsum(materials[:-1, 0]) * 1000
    for depth in interfaces:
        assert np.isclose(depths, depth).any()
    source = [float(-horizontal[0]), float(-transverse[0]), 750.0]
    lengths = [float(np.ptp(axis)) for axis in (horizontal, transverse, depths)]
    stride = round(0.005 / solver_dt)
    minimum = (gll_quadrature_points(5)[1] + 1) * 0.5 * 500 / 3
    safety = float(5000 * 0.005 / ((stride - 0.5) * minimum))
    text = (
        TEMPLATE.read_text()
        + f"""
nx_elements,ny_elements,nz_elements={len(horizontal) - 1},{len(transverse) - 1},{len(depths) - 1}
lx,ly,lz={lengths}
polynomial_order=5
output_dt_s=0.005
total_duration_s={steps * solver_dt if steps else 3.0}
cfl_safety={safety}
n_ranks=1
pml_thickness=dict.fromkeys(pml_thickness,4)
pml_thickness['zmin']=0
source_x_m,source_y_m,source_z_m={source}
source_force_vector=[0.,0.,1.]
f0_for_pml_hz=attenuation_reference_frequency_hz={broadband.FREQUENCY_HZ}
{_station_config(np.array(source), broadband.OFFSETS, 0.005)}
from results.sls.broadband import pulse as stf_func
layers=np.array({materials.tolist()})
def material(depth,column):
    return layers[np.searchsorted({interfaces.tolist()},depth,side='right'),column]
def vp_m_s(x_m,y_m,z_m):
    return 1000.*material(z_m,2)
def vs_m_s(x_m,y_m,z_m):
    return 1000.*material(z_m,1)
def density_kg_m3(x_m,y_m,z_m):
    return 1000.*material(z_m,3)
def q_mu(depth):
    return material(depth,4)
def q_kappa(depth):
    return material(depth,5)
"""
    )
    return (
        text,
        (horizontal - horizontal[0], transverse - transverse[0], depths),
        materials,
        source,
    )


def reflection_bound(axes, source, speeds):
    """Lower bound on the first return from any absorbing face, in seconds."""
    horizontal = min(
        abs(2 * (axis[index] - source[direction]) - broadband.OFFSETS[:, direction]).min()
        for direction, axis in enumerate(axes[:2])
        for index in (4, -5)
    )
    depths = axes[2]
    fastest = max(speeds)
    bottom = (2 * depths[-5] - source[2]) / fastest
    # A side path either stays above the fastest layer or crosses the overburden.
    # In each slab, ds/v >= |dx|/vmax + |dz| sqrt(1/v^2 - 1/vmax^2).
    first = np.argmax(speeds)
    widths = np.diff(depths)[:first]
    vertical = widths + np.clip(depths[1 : first + 1] - source[2], 0, widths)
    penalty = vertical @ np.sqrt(1 / speeds[:first] ** 2 - 1 / fastest**2)
    shallow = horizontal / max(speeds[:first]) if first else np.inf
    return min(bottom, shallow, horizontal / fastest + penalty)


def check_layers(directory, axes, materials, source, solver_dt):
    with h5py.File(directory / "config.h5") as config, h5py.File(directory / "model.h5") as model:
        simulation = config["simulation"].attrs
        assert abs(simulation["solver_dt"] - solver_dt) < 1e-12
        assert simulation["restart_dt_s"] == 0 and not config["output/wavefield"].attrs["enabled"]
        np.testing.assert_allclose(
            config["source/stf_values"][:], broadband.pulse(config["source/stf_t"][:]), atol=1e-12
        )
        np.testing.assert_allclose([config["source"].attrs[key] for key in "xyz"], source)
        cells = model["field/cell"]
        # Verify one-sided material sampling at all depths, including the transitions.
        plane = (len(axes[0]) - 1) * (len(axes[1]) - 1)
        midpoints = 0.5 * (axes[2][1:] + axes[2][:-1])
        indices = np.searchsorted(np.cumsum(materials[:-1, 0]) * 1000, midpoints)
        expected = broadband.relaxation(materials)[indices]
        for k, key in enumerate(("sigma", "epsilon_mu", "epsilon_kappa")):
            actual = cells["tau_" + key][::plane].reshape(len(indices), -1, 3)
            np.testing.assert_allclose(
                actual, np.broadcast_to(expected[:, k, None], actual.shape), atol=1e-12, rtol=1e-12
            )
        speeds = (
            np.sqrt(
                (cells["lambda"][::plane] + 2 * cells["mu"][::plane]) / cells["density"][::plane]
            )
            .reshape(len(indices), -1)
            .max(axis=1)
        )
        arrival = reflection_bound(axes, source, speeds)
        print("earliest layer reflection lower bound s", arrival)
        assert arrival > 3.0


def layer(archive, name, subdivisions=6, lossless=False, solver_dt=0.001, steps=None):
    text, axes, materials, source = layer_config(name, subdivisions, lossless, solver_dt, steps)
    os.environ["SEM_BIN_DIR"] = str(ROOT / "bin")
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as workspace:
        directory = Path(workspace)
        (directory / "config.py").write_text(text)
        _write_rectilinear_topology(directory / "model.h5", *axes)
        execute(directory, sys.executable, "-m", "preprocess")
        check_layers(directory, axes, materials, source, solver_dt)
        data = run_stations(directory, archive)
        np.testing.assert_allclose(data["coords"] - source, broadband.OFFSETS)
        np.testing.assert_allclose(
            data["time_s"], broadband.TIMES[: round(steps * solver_dt / 0.005) if steps else None]
        )
        return data["displacement"]


def layered_scan(archive):
    passed = True
    for name in broadband.NAMES:
        reference, elastic = broadband.references(archive, name)
        measured = {}
        for label, subdivisions, lossless, solver_dt in (
            ("coarse", 4, False, 0.001),
            ("middle", 5, False, 0.001),
            ("fine", 6, False, 0.001),
            ("half", 6, False, 0.0005),
            ("elastic", 6, True, 0.001),
        ):
            destination = archive / name / label
            trace = layer(destination, name, subdivisions, lossless, solver_dt)
            measured[label] = trace[:, :, [0, 2]]
            target = elastic if lossless else reference
            broadband.diagnostics(destination, label, measured[label], target)
            result = broadband.assess(trace, target, f"{name}/{label}")
            if label not in ("coarse", "middle"):
                passed &= result
        trend = [
            broadband.errors(measured[label], reference).max()
            for label in ("coarse", "middle", "fine")
        ]
        print(
            name,
            "worst horizontal refinement errors",
            trend,
            "decreasing",
            bool(np.all(np.diff(trend) < 0)),
        )
        passed &= broadband.check_differences(
            measured["fine"], measured["half"], measured["elastic"], reference, elastic
        )
    assert passed
