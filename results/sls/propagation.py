"""Reproduce the old full-space error increase and run station-only wide-band cases."""

import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from examples._shared.sls_reference import check_material, green, response
from results.sls.convergence import _build_fullspace_specs
from results.sls.station_cases import prepare, solve


def settings(
    shape,
    spacing,
    order,
    layers,
    source,
    offsets,
    duration,
    main,
    quality,
    interval=0.01,
    safety=0.5,
    force=(0.8, 0.6, 0.0),
):
    return f"""
nx_elements,ny_elements,nz_elements={tuple(map(int, shape))}
lx,ly,lz={tuple(map(float, np.array(shape) * spacing))}
polynomial_order={order}
pml_thickness=dict.fromkeys(pml_thickness,{layers})
source_x_m,source_y_m,source_z_m={tuple(map(float, source))}
source_force_vector={list(force)}
total_duration_s={duration}
output_dt_s={interval}
station_output['dt_s']=output_dt_s
station_output['fields']=['displacement']
station_output['stations']=[dict(name=f'R{{index}}',x_m=source_x_m+offset_x,y_m=source_y_m+offset_y,z_m=source_z_m+offset_z)
    for index,(offset_x,offset_y,offset_z) in enumerate({np.asarray(offsets).tolist()})]
n_ranks=8
cfl_safety={safety}
q_mu,q_kappa={quality}
f0_for_pml_hz={main}
def stf_func(time_s):
    phase=np.pi*({main}*time_s-1.2)
    return source_force_amplitude_n*(1-2*phase**2)*np.exp(-phase**2)
"""


def run(root, name, config, backend, precision, physics="viscoelastic", stride=None):
    root.mkdir(exist_ok=True, parents=True)
    destination = root / name
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as workspace:
        directory = Path(workspace) / "case"
        solver_dt, actual_stride = prepare(directory, config)
        if stride:
            assert actual_stride == stride
        print(name, solver_dt, actual_stride, flush=True)
        if physics == "viscoelastic":
            with h5py.File(directory / "model.h5") as model:
                times = check_material(model["field/cell"])
                np.save(destination / "times.npy", times)
            if name.split("-")[0] in ("coupled", "shear", "bulk"):
                with h5py.File(directory / "config.h5") as handle:
                    simulation = handle["simulation"].attrs
                    shape = [simulation[f"n{key}_elements"] for key in "xyz"]
                    layers = simulation["pml_xmin"]
                    spacing = 2000 / layers
                    source = np.array([handle["source"].attrs[key] for key in "xyz"])
                    offsets = handle["output/stations/coords"][:] - source
                    first = mirror_arrivals(shape, spacing, layers, source, offsets, times).min()
                    print("earliest mirror arrival", first)
                    assert first > solver_dt * simulation["nsteps"]
        for filename in ("config.py", "config.h5"):
            shutil.copy(directory / filename, destination)
        records = solve(directory, backend, precision, physics)
        shutil.copy(directory / f"{backend}-{precision}" / "stations.h5", destination)
    return records


def windows(values, reference):
    difference = values[:120] - reference[:120]
    norms = np.linalg.norm(reference[:120], axis=(0, 2))
    return np.stack(
        [
            np.linalg.norm(part, axis=(0, 2)) / norms
            for part in (difference[:80], difference[80:], difference)
        ]
    )


def mirror_arrivals(shape, spacing, layers, source, offsets, times):
    stress, shear, bulk = times

    def speed_squared(strain, reference):
        return reference * (strain / stress).sum() / response(1, stress, strain).real

    shear_squared = speed_squared(shear, 3000**2)
    bulk_squared = speed_squared(bulk, 5000**2 - 4 * 3000**2 / 3)
    speeds = np.sqrt([bulk_squared + 4 * shear_squared / 3, shear_squared])
    images = []
    for axis in range(3):
        for boundary in (layers, shape[axis] - layers):
            image = np.zeros(3)
            image[axis] = 2 * (boundary * spacing - source[axis])
            images.append(image)
    lengths = np.linalg.norm(offsets[:, None] - np.array(images), axis=2)
    return lengths.min(axis=1)[:, None] / speeds


def historical(root, backend):
    specs = {case["name"]: case for case in _build_fullspace_specs()}
    impacts = []
    for fine, key in enumerate(("joint_wide_pml5_dt2", "joint_fine_h667")):
        spec = specs[key]
        spacing = spec["lx"] / spec["nx"]
        modes = (
            [("base", 0, 0, 6)]
            if backend == "cuda"
            else [
                ("base", 0, 0, 15),
                ("thick", 0, 6 if fine else 5, 15),
                ("expanded", 16 if fine else 10, 0, 6),
            ]
        )
        for label, extra, width, duration in modes:
            shift = extra + width
            shape = [spec["n" + axis] + 2 * shift for axis in "xyz"]
            source = np.array(spec["source"]) + spacing * shift
            config = settings(
                shape,
                spacing,
                4,
                spec["pml"] + width,
                source,
                spec["offsets"],
                duration,
                1,
                (20.0, 20.0),
                0.05,
                spec["cfl_safety"],
                (1.0, 0.0, 0.0),
            )
            name = f"{key}-{backend}-{label}"
            records = run(root, name, config, backend, 32, stride=6)
            with h5py.File(root / name / "config.h5") as handle:
                solver_dt = handle["simulation"].attrs["solver_dt"]
                assert abs(solver_dt - 1 / 120) < 1e-12
                signal = handle["source/stf_values"][:]
            times = np.load(root / name / "times.npy")
            for layers in (spec["pml"] + width, 0):
                arrivals = mirror_arrivals(shape, spacing, layers, source, spec["offsets"], times)
                print(name, "mirror layers, P/S peak estimates", layers, arrivals + 1.2)
                if extra:
                    assert arrivals.min() > duration
            reference = green(
                times, solver_dt, signal[:720], spec["offsets"], np.array([1, 0, 0])
            )[::6]
            values = records["displacement"]
            print(
                name,
                "early late total",
                windows(values, reference),
                "rounded",
                windows(values.astype(np.float32), reference),
                flush=True,
            )
            if label == "base":
                original = values
            if label == "expanded":
                impacts.append(windows(original, reference) - windows(values, reference))
                print(
                    "boundary difference",
                    windows(original[:120] - values[:120] + reference[:120], reference),
                    impacts[-1],
                )
    if impacts:
        print("fine minus coarse", impacts[1] - impacts[0])


def wide_config(high, expanded, quality, duration=None, order=None):
    spacing = 2000 / 3 if high else 1000.0
    extra = int(expanded) * (1 if high else 2)
    shape = np.array([57, 54, 54] if high else [41, 39, 39]) + 2 * extra
    source = np.full(3, (16500 if high else 18000) + extra * spacing)
    offsets = np.array(
        [
            radius * direction
            for direction in (np.array([1.0, 0, 0]), np.ones(3) / np.sqrt(3))
            for radius in (3000, 5000, 6000, 10000)
        ]
    )
    return settings(
        shape,
        spacing,
        order or (5 if high else 4),
        3 if high else 2,
        source,
        offsets,
        duration or (5.5 if high else 6.0),
        1.5 if high else 1.0,
        quality,
    )


def wide(root, high):
    from results.sls.spectrum import GROUPS, controls, evaluate

    controls()
    backend = 8
    root.mkdir(exist_ok=True, parents=True)
    for group in ("coupled", "elastic", "shear", "bulk"):
        for expanded in (False, True):
            name = group + ("-expanded" if expanded else "-original")
            run(
                root,
                name,
                wide_config(high, expanded, GROUPS[group], order=5),
                backend,
                64,
                "elastic" if group == "elastic" else "viscoelastic",
                stride=2,
            )
    passed = evaluate(root, high)
    if evaluate(root, high, ("coupled", "elastic")):
        for group, physics in (("coupled", "viscoelastic"), ("elastic", "elastic")):
            run(
                root,
                group + "-fp32",
                wide_config(high, False, GROUPS[group], order=5),
                backend,
                32,
                physics,
                stride=2,
            )
        passed &= evaluate(root, high, ("coupled", "elastic"), single=True)
    return passed


def waveform_gate(root, backend):
    from results.sls.spectrum import GROUPS, analytical, direct

    config = wide_config(False, False, GROUPS["coupled"])
    records = run(root, "coupled-original", config, backend, 64, stride=2)
    metrics = direct(False, records["displacement"], analytical(False, "coupled")[0], verbose=True)
    return metrics.shape == (24, 3) and metrics[:, 2].all()


def time_control(root):
    from results.sls.spectrum import GROUPS, analytical, transfer

    records = []
    targets = []
    for group in ("shear", "elastic"):
        config = wide_config(False, False, GROUPS[group]) + "\ncfl_safety=0.08\n"
        physics = "elastic" if group == "elastic" else "viscoelastic"
        records.append(
            run(root, group + "-half", config, "cuda", 64, physics, stride=4)["displacement"]
        )
        targets.append(analytical(False, group, 0.0025)[0])
    ratio = transfer(*records, [12]) / transfer(*targets, [12])
    print("2 Hz shear radial amplitude error", abs(ratio[0, 0, 0]) - 1)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    mode = sys.argv[2]
    if mode == "waveform":
        raise SystemExit(0 if waveform_gate(root, "cuda" if sys.argv[3] == "cuda" else 8) else 1)
    if mode == "time-control":
        time_control(root)
    if mode in ("wide-low", "wide-high"):
        raise SystemExit(0 if wide(root, mode == "wide-high") else 1)
    if mode in ("cuda", "mpi"):
        historical(root, "cuda" if mode == "cuda" else 8)
    elif mode in ("low", "high"):
        high = mode == "high"
        run(
            root,
            "pilot-" + mode,
            wide_config(high, True, (25.0, 35.0), 0.05),
            8 if high else "cuda",
            64,
        )
