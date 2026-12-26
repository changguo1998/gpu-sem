#!/usr/bin/env python3
"""Compare SEM wavefield output against analytical full-space Stokes solution.

For a full-space setup (all PML boundaries, source away from boundaries),
the full-space Stokes solution is the exact reference — no free-surface
reflections to exclude. The source is treated as piecewise linear on the
solver time grid, with fractional P/S delays and exact near-field primitives.
Comparison uses the entire waveform.

For a half-space setup (free surface at z=0), comparison is time-windowed
to before the first surface-reflected phase.

PARAMETER CONSISTENCY (source of truth = the SEM run artifacts):

All analytical-side physical parameters are read from the SEM run's own
output files instead of being duplicated here:

  * source time function  -> config.h5:/source/stf_values + /source/stf_t
                             (the exact STF the solver used, sampled at
                             solver_dt by the preprocessor; the force
                             amplitude is embedded in these values)
  * source location       -> config.h5:/source/{x,y,z}
  * source force vector   -> config.h5:/source/force_vector
  * time step             -> config.h5:/output/wavefield (fallback /simulation)
  * material (vp, vs, rho)-> model.h5:/field/cell/{vp,vs,density}
                             (representative value = median)

Usage:
    python3 analytical_compare.py <output_dir> [--source x y z]
        [--config-h5 PATH] [--model-h5 PATH] [--fullspace]
"""

import os
import sys

import h5py
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from analytical_green import (  # noqa: E402
    first_surface_reflected_arrival_time_s,
    relative_l2_error,
    stokes_displacement_green_tensor,
    wavelet_correlation,
)
from sem_output import (  # noqa: E402
    load_wavefield_index,
    load_wavefield_subset,
    project_green_tensor,
)
from stokes_reference import stokes_displacement_piecewise_linear  # noqa: E402

MIN_ACCEPTABLE_SCALE = 0.8
MAX_ACCEPTABLE_SCALE = 1.2


def _to_float(value, name: str) -> float:
    """Convert a value to float, giving a descriptive error on invalid input.

    All numeric conversions in this script go through here so a corrupt or
    mismatched SEM artifact fails with a named verdict instead of a bare
    ValueError.
    """
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot parse {name} as float: {value!r}") from exc


def _to_int(value, name: str) -> int:
    """Convert a value to int, giving a descriptive error on invalid input."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot parse {name} as int: {value!r}") from exc


def find_artifacts(
    output_dir: str, config_h5: str | None, model_h5: str | None
) -> tuple[str, str]:
    """Locate config.h5 / model.h5 (given path, else output_dir's parent)."""
    case_dir = os.path.abspath(os.path.join(output_dir, os.pardir))
    config_path = config_h5 or os.path.join(case_dir, "config.h5")
    model_path = model_h5 or os.path.join(case_dir, "model.h5")
    missing = [p for p in (config_path, model_path) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            "SEM artifacts not found: "
            + ", ".join(missing)
            + " (pass --config-h5/--model-h5, or keep them next to output/)"
        )
    return config_path, model_path


def load_sem_parameters(config_h5: str, model_h5: str, n_steps: int) -> dict:
    """Read the SEM parameters the analytical solution must reproduce."""
    with h5py.File(config_h5, "r") as f:
        if not ("source/stf_t" in f and "source/stf_values" in f):
            raise KeyError(f"{config_h5}: missing /source/stf_t or /source/stf_values")
        stf_time = np.asarray(f["source/stf_t"], dtype=np.float64)
        stf_values = np.asarray(f["source/stf_values"], dtype=np.float64)
        source_xyz = np.array(
            [
                _to_float(np.asarray(f["source"].attrs["x"]), "source.x"),
                _to_float(np.asarray(f["source"].attrs["y"]), "source.y"),
                _to_float(np.asarray(f["source"].attrs["z"]), "source.z"),
            ],
            dtype=np.float64,
        )
        if "source/force_vector" in f:
            force_vector = np.asarray(f["source/force_vector"], dtype=np.float64).reshape(3)
        else:
            force_vector = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        sim_attrs = f["simulation"].attrs
        output_dt_s = _to_float(np.asarray(sim_attrs["output_dt_s"]), "simulation.output_dt_s")
        solver_dt_s = _to_float(
            np.asarray(sim_attrs.get("solver_dt", output_dt_s)), "simulation.solver_dt"
        )
        snapshot_stride = _to_int(
            np.asarray(sim_attrs.get("snapshot_stride", 1)), "simulation.snapshot_stride"
        )
        nsteps_artifact = _to_int(np.asarray(sim_attrs["nsteps"]), "simulation.nsteps")

        if "output/wavefield" in f:
            wf_attrs = f["output/wavefield"].attrs
            if int(wf_attrs.get("enabled", 0)):
                if "dt_s" in wf_attrs:
                    output_dt_s = _to_float(np.asarray(wf_attrs["dt_s"]), "output.wavefield.dt_s")
                if "stride" in wf_attrs:
                    snapshot_stride = _to_int(
                        np.asarray(wf_attrs["stride"]), "output.wavefield.stride"
                    )

    with h5py.File(model_h5, "r") as f:

        def _median(path: str) -> float:
            data = np.asarray(f[path], dtype=np.float64)
            return _to_float(np.median(data.ravel()), "model material")

        vp = _median("field/cell/vp")
        vs = _median("field/cell/vs")
        rho = _median("field/cell/density")

    # Validate the solver STF grid and output sampling relation.
    stf_dt = (
        _to_float(stf_time[1] - stf_time[0], "stf_time.dt") if len(stf_time) > 1 else solver_dt_s
    )
    if not np.isclose(stf_dt, solver_dt_s, rtol=1e-9, atol=1e-12):
        raise ValueError(
            f"config.h5 STF dt={stf_dt} != solver_dt={solver_dt_s} — invalid STF grid"
        )
    if snapshot_stride < 1 or not np.isclose(
        solver_dt_s * snapshot_stride, output_dt_s, rtol=1e-9, atol=1e-12
    ):
        raise ValueError(
            f"solver_dt={solver_dt_s} * snapshot_stride={snapshot_stride} != "
            f"output_dt_s={output_dt_s} — invalid output sampling"
        )

    # Recorded frames must equal the solver steps sampled at snapshot_stride.
    expected_frames = (nsteps_artifact + snapshot_stride - 1) // snapshot_stride
    if n_steps != expected_frames:
        raise ValueError(
            f"recorded frames ({n_steps}) != expected output frames ({expected_frames}) "
            f"from config nsteps={nsteps_artifact}, snapshot_stride={snapshot_stride} — "
            "stale/mixed-run records; re-run the pipeline"
        )
    output_stf_values = stf_values[::snapshot_stride][:n_steps]
    if len(output_stf_values) < n_steps:
        raise ValueError(
            f"config.h5 STF shorter ({len(stf_values)}) than recorded frames ({n_steps})"
        )

    return {
        "vp_m_s": vp,
        "vs_m_s": vs,
        "density_kg_m3": rho,
        "source_xyz": source_xyz,
        "force_vector": force_vector,
        "output_dt_s": output_dt_s,
        "solver_dt_s": solver_dt_s,
        "stf_time": stf_time,
        "stf_values": stf_values,
        "output_stf_values": output_stf_values,
    }


def interior_bounds_from_config(config_h5: str, model_h5: str) -> np.ndarray:
    """Per-axis [lo, hi] bounds of the non-PML interior, derived from artifacts.

    PML thicknesses are stored in config.h5 /simulation attrs as element
    counts (pml_xmin, ...). Element size = real mesh extent / n_elements, and
    the real mesh extent must come from model.h5 cell coords (0..18000 here) —
    NOT from the Green's-function tile coords, which are cropped to the
    recording region and would give a wrong element size. Deriving the
    interior from the CURRENT run's geometry (instead of a hardcoded box)
    keeps the receiver sample inside the true physical interior — a stale box
    silently mixes PML-region vertices into the comparison and drags the
    correlation down.
    """
    with h5py.File(config_h5, "r") as f:
        sim = f["/simulation"]
        n_elem = np.array(
            [
                _to_int(np.asarray(sim.attrs["nx_elements"]), "nx_elements"),
                _to_int(np.asarray(sim.attrs["ny_elements"]), "ny_elements"),
                _to_int(np.asarray(sim.attrs["nz_elements"]), "nz_elements"),
            ]
        )
        pml_min = np.array(
            [
                _to_int(np.asarray(sim.attrs[f"pml_{axis}min"]), f"pml_{axis}min")
                for axis in ("x", "y", "z")
            ]
        )
        pml_max = np.array(
            [
                _to_int(np.asarray(sim.attrs[f"pml_{axis}max"]), f"pml_{axis}max")
                for axis in ("x", "y", "z")
            ]
        )
    with h5py.File(model_h5, "r") as f:
        # /field/cell/coords is (n_cell, NGLL, NGLL, NGLL, 3) — per-cell GLL
        # nodes, so reduce over the node axes to get per-axis domain extent.
        cell_coords = np.asarray(f["/field/cell/coords"])
        extent = cell_coords.max(axis=(0, 1, 2, 3)) - cell_coords.min(axis=(0, 1, 2, 3))
    element_size = extent / n_elem
    bounds = np.stack([pml_min * element_size, extent - pml_max * element_size], axis=1)
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError(f"config.h5 PML covers the whole domain ({bounds}) — bad interior box")
    return bounds


def _nearest_node_indices(coords, points) -> list:
    """Index of the nearest recorded GLL node for each fixed physical point.

    The analytical solution is evaluated at the NEAREST NODE'S true
    coordinates (not the nominal point), so a coarse mesh only changes which
    node is sampled, never injecting an h-dependent position/phase error.
    """
    coords = np.asarray(coords, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"--fixed-receivers must be an (N,3) array, got {points.shape}")
    try:
        from scipy.spatial import cKDTree  # scipy is present in the project venv

        _, idx = cKDTree(coords).query(points, k=1)
        return list(map(int, idx))
    except ImportError:
        # Fallback without scipy: chunked brute force.
        best: list[int] = []
        for point in points:
            delta = coords - point
            best.append(int(np.argmin(np.einsum("ij,ij->i", delta, delta))))
        return list(map(int, np.unique(best)))


def load_sem_wavefield(output_dir: str, partitions_dir: str | None = None) -> dict:
    """Load wavefield metadata and merged coordinates without loading field arrays."""
    return load_wavefield_index(output_dir, partitions_dir=partitions_dir)


def load_sampled_displacement(sem: dict, sample_indices: list[int]) -> np.ndarray:
    """Load displacement traces only for selected flat GLL node indices."""
    if "displacement" not in sem["field_dtypes"]:
        raise ValueError(
            f"{sem['output_dir']}: displacement dataset is required for Stokes comparison; "
            "enable 'displacement' in wavefield_output.fields"
        )
    return load_wavefield_subset(sem, sample_indices, field="displacement")


def parse_args() -> dict:
    """Parse command-line arguments."""
    args = {
        "source": None,
        "fullspace": False,
        "output_dir": None,
        "config_h5": None,
        "model_h5": None,
        "interior_box": None,
        "fixed_receivers": None,
    }
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--source" and i + 3 < len(sys.argv):
            args["source"] = np.array(
                [
                    _to_float(sys.argv[i + 1], "--source x"),
                    _to_float(sys.argv[i + 2], "--source y"),
                    _to_float(sys.argv[i + 3], "--source z"),
                ],
                dtype=np.float64,
            )
            i += 4
        elif sys.argv[i] == "--fullspace":
            args["fullspace"] = True
            i += 1
        elif sys.argv[i] == "--config-h5" and i + 1 < len(sys.argv):
            args["config_h5"] = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--model-h5" and i + 1 < len(sys.argv):
            args["model_h5"] = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--interior-box" and i + 2 < len(sys.argv):
            args["interior_box"] = (
                _to_float(sys.argv[i + 1], "--interior-box lo"),
                _to_float(sys.argv[i + 2], "--interior-box hi"),
            )
            i += 3
        elif sys.argv[i] == "--fixed-receivers" and i + 1 < len(sys.argv):
            args["fixed_receivers"] = sys.argv[i + 1]
            i += 2
        elif not args["output_dir"]:
            args["output_dir"] = sys.argv[i]
            i += 1
        else:
            i += 1
    return args


def best_fit_scale(sem_samps: np.ndarray, ana_samps: np.ndarray) -> float:
    """Least-squares SEM = scale * analytical scale fitting.

    Returns scale s minimizing ||sem - s*ana|| (reported alongside the raw
    metrics; makes the documented ~3x SEM amplitude factor explicit).
    """
    denom = _to_float(np.dot(ana_samps, ana_samps), "scale denom")
    if denom < 1e-300:
        return 1.0
    return _to_float(np.dot(sem_samps, ana_samps) / denom, "scale")


def amplitude_scale_is_acceptable(scale: float) -> bool:
    """Return whether the absolute SEM amplitude agrees with the reference."""
    return MIN_ACCEPTABLE_SCALE <= scale <= MAX_ACCEPTABLE_SCALE


def scale_fitted_relative_l2(
    sem_samples: np.ndarray, analytical_samples: np.ndarray
) -> tuple[float, float]:
    """Fit analytical amplitude to SEM and return a scale-invariant relative L2."""
    scale = best_fit_scale(sem_samples, analytical_samples)
    return scale, relative_l2_error(sem_samples, scale * analytical_samples)


def run(
    output_dir,
    source_override=None,
    fullspace=False,
    config_h5=None,
    model_h5=None,
    interior_box=None,
    fixed_receivers=None,
):
    """Run analytical comparison; returns exit code."""
    print(f"Loading SEM wavefield from {output_dir} ...")
    sem = load_sem_wavefield(output_dir)
    n_steps = sem["n_steps"]
    dt_s = sem["dt_s"]
    coords = sem["coords"]
    n_vertex = coords.shape[0]
    total_s = n_steps * dt_s
    print(f"  n_steps={n_steps}, dt_s={dt_s:.4f}s, n_nodes={n_vertex}, duration={total_s:.2f}s")

    # Read SEM parameters from the run artifacts (source of truth).
    config_path, model_path = find_artifacts(output_dir, config_h5, model_h5)
    print(f"  SEM params from {os.path.basename(config_path)} + {os.path.basename(model_path)}")
    params = load_sem_parameters(config_path, model_path, n_steps)
    vp = params["vp_m_s"]
    vs = params["vs_m_s"]
    rho = params["density_kg_m3"]
    source_xyz = params["source_xyz"]
    force_vector = params["force_vector"]
    stf_time = params["stf_time"]
    stf_values = params["stf_values"]
    output_stf_values = params["output_stf_values"]
    output_dt_s = params["output_dt_s"]

    if not np.isclose(dt_s, output_dt_s, rtol=1e-9, atol=1e-12):
        raise RuntimeError(
            f"wavefield dt={dt_s} != config.h5 output_dt_s={output_dt_s} — refusing to compare "
            "(STF and records would be misaligned)"
        )

    if source_override is not None:
        if not np.allclose(source_override, source_xyz, rtol=1e-9, atol=1e-6):
            raise ValueError(
                f"--source {source_override} != config.h5 source {source_xyz} — "
                "refusing ambiguous comparison; omit --source to use the SEM source"
            )
        source_xyz = source_override

    print(
        f"  source: {source_xyz}, force_vector: {force_vector}, "
        f"mode: {'fullspace' if fullspace else 'halfspace'}"
    )
    print(f"  material: vp={vp:.1f}, vs={vs:.1f}, rho={rho:.1f} (from model.h5)")

    stf_centered = stf_values - _to_float(np.mean(stf_values), "stf mean")
    spec = np.abs(np.fft.rfft(stf_centered))
    freqs = np.fft.rfftfreq(len(stf_values), params["solver_dt_s"])
    f_dom = _to_float(freqs[1:][np.argmax(spec[1:])], "stf dominant frequency")
    lambda_s = vs / f_dom
    output_time_s = np.asarray(sem["time_s"], dtype=np.float64)
    print(f"  SEM STF dominant frequency: {f_dom:.3f} Hz (lambda_s={lambda_s:.0f} m)")

    if fixed_receivers is not None:
        points = np.asarray(np.load(fixed_receivers), dtype=np.float64)
        sample_indices = _nearest_node_indices(coords, points)
        print(
            f"  {len(points)} fixed receivers -> {len(set(sample_indices))} unique "
            "nearest recorded GLL nodes"
        )
        stride = 0
    elif fullspace:
        if interior_box is not None:
            lo = np.array([interior_box[0]] * 3)
            hi = np.array([interior_box[1]] * 3)
        else:
            bounds = interior_bounds_from_config(config_path, model_path)
            lo, hi = bounds[:, 0], bounds[:, 1]
        interior_mask = (
            (coords[:, 0] >= lo[0])
            & (coords[:, 0] <= hi[0])
            & (coords[:, 1] >= lo[1])
            & (coords[:, 1] <= hi[1])
            & (coords[:, 2] >= lo[2])
            & (coords[:, 2] <= hi[2])
        )
        interior_indices = list(map(int, np.where(interior_mask)[0]))
        n_interior = len(interior_indices)
        print(
            f"  interior vertices (non-PML): {n_interior}/{n_vertex} "
            f"(box {lo[0]:.0f}..{hi[0]:.0f} m)"
        )
        stride = max(1, n_interior // 50)
        sample_indices = interior_indices[::stride][:50]
    else:
        stride = max(1, n_vertex // 100)
        sample_indices = list(range(0, n_vertex, stride))[:100]
    if stride:
        print(f"  sampling {len(sample_indices)} receivers (stride={stride})")
    else:
        print(f"  sampling {len(sample_indices)} receivers (fixed physical points)")
    sampled_displacement = load_sampled_displacement(sem, sample_indices)

    all_corrs = []
    all_l2 = []
    all_sem = []
    all_ana = []
    dist_bins = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, np.inf)]
    bin_corrs = {b: [] for b in dist_bins}

    for sample_position, pt_idx in enumerate(sample_indices):
        receiver = np.asarray(coords[pt_idx], dtype=np.float64)

        if fullspace:
            cutoff = n_steps
        else:
            try:
                t_refl = first_surface_reflected_arrival_time_s(receiver, source_xyz, vp)
                cutoff = min(n_steps, int(t_refl / dt_s) + 1)
            except ValueError:
                continue
            if cutoff < 10:
                continue

        if fullspace:
            tensor = stokes_displacement_piecewise_linear(
                receiver, source_xyz, vp, vs, rho, output_time_s, stf_time, stf_values
            )
            analytical = project_green_tensor(tensor, force_vector)
        else:
            analytical = sum(
                force_vector[force_dir]
                * stokes_displacement_green_tensor(
                    receiver, source_xyz, force_dir, vp, vs, rho, output_stf_values, dt_s
                )
                for force_dir in range(3)
            )

        r = _to_float(np.linalg.norm(receiver - source_xyz), "receiver distance")
        recv_corrs = []

        for disp_comp in range(3):
            sem_wave = sampled_displacement[:cutoff, sample_position, disp_comp]
            ana_wave = analytical[:cutoff, disp_comp]

            c = wavelet_correlation(sem_wave, ana_wave)
            e = relative_l2_error(sem_wave, ana_wave)
            recv_corrs.append(c)
            all_corrs.append(c)
            all_l2.append(e)
            all_sem.append(sem_wave)
            all_ana.append(ana_wave)

        for lo, hi in dist_bins:
            if lo <= r / lambda_s < hi:
                bin_corrs[(lo, hi)].append(_to_float(np.mean(recv_corrs), "bin corr"))
                break

    if not all_corrs:
        print("\nFAILED: no valid comparisons")
        return 1

    mean_corr = _to_float(np.mean(all_corrs), "overall corr")
    mean_l2 = _to_float(np.mean(all_l2), "overall l2")
    sem_flat = np.concatenate([w.reshape(-1) for w in all_sem])
    ana_flat = np.concatenate([w.reshape(-1) for w in all_ana])
    scale, fitted_l2 = scale_fitted_relative_l2(sem_flat, ana_flat)

    print(f"\n{'=' * 60}")
    print(f" OVERALL: mean_corr={mean_corr:.4f}, mean_l2={mean_l2:.4f}")
    print(f" best-fit scale (SEM/analytical)={scale:.3f}, scale-fitted L2={fitted_l2:.4f}")
    print(f"{'=' * 60}")

    print("\n  correlation vs receiver distance (in S wavelengths, f0 from SEM STF):")
    for (lo, hi), cs in bin_corrs.items():
        if cs:
            tag = "inf" if hi == np.inf else f"{hi:.1f}"
            print(f"    r/lambda_s in [{lo:.1f}, {tag}): n={len(cs)}, mean_corr={np.mean(cs):.4f}")

    if not all(np.isfinite(metric) for metric in (mean_corr, mean_l2, scale, fitted_l2)):
        print("\nFAILED: non-finite comparison metric detected")
        return 1

    if not amplitude_scale_is_acceptable(scale):
        print(
            f"\nFAILED: best-fit scale={scale:.3f} outside "
            f"[{MIN_ACCEPTABLE_SCALE:.1f}, {MAX_ACCEPTABLE_SCALE:.1f}]"
        )
        return 1

    if mean_corr >= 0.95:
        print(f"\nPASSED: mean_corr={mean_corr:.4f} >= 0.95")
        return 0
    elif mean_corr >= 0.80:
        print(f"\nWARNING: mean_corr={mean_corr:.4f} in [0.80, 0.95)")
        return 0
    else:
        print(f"\nFAILED: mean_corr={mean_corr:.4f} < 0.80")
        return 1


if __name__ == "__main__":
    args = parse_args()
    if not args["output_dir"]:
        print(
            f"Usage: {sys.argv[0]} <output_dir> [--source x y z] [--fullspace] "
            "[--interior-box LO HI] [--fixed-receivers FILE]"
        )
        sys.exit(1)
    sys.exit(
        run(
            args["output_dir"],
            args["source"],
            args["fullspace"],
            args["config_h5"],
            args["model_h5"],
            args["interior_box"],
            args["fixed_receivers"],
        )
    )
