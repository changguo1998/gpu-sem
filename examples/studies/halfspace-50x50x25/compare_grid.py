#!/usr/bin/env python3
"""Compare the large half-space run with Lamb solutions over distance and depth."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

CASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CASE_DIR.parents[2]
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

from examples._shared.sem_output import (  # noqa: E402
    find_station_index,
    load_station_output,
    project_green_tensor,
)
from examples.canonical.halfspace.reference_sampling import (  # noqa: E402
    converged_displacement,
    sampled_displacement,
)

FORCE_DIRECTION_INDEX = {"x": 0, "y": 1, "z": 2}


def load_station_displacement(
    case_dir: Path, receiver_xyz_m: np.ndarray, tolerance_m: float = 10.0
) -> tuple[np.ndarray, np.ndarray]:
    """Load (time_s, displacement) for the station matching receiver_xyz_m."""
    station_data = load_station_output(case_dir / "output")
    index = find_station_index(station_data, receiver_xyz_m, tolerance_m=tolerance_m)
    return (
        np.asarray(station_data["time_s"], dtype=np.float64),
        np.asarray(station_data["displacement"][:, index, :], dtype=np.float64),
    )


def _metrics(
    time_s: np.ndarray, reference: np.ndarray, sem: np.ndarray, end_time_s: float
) -> tuple[float, float, float]:
    mask = time_s < end_time_s
    reference_samples = reference[mask].reshape(-1)
    sem_samples = sem[mask].reshape(-1)
    reference_norm_squared = float(np.dot(reference_samples, reference_samples))
    if reference_norm_squared < 1.0e-300:
        raise ValueError(f"reference norm is zero before {end_time_s:g} s")
    scale = float(np.dot(sem_samples, reference_samples) / reference_norm_squared)
    fitted_reference = scale * reference_samples
    fitted_relative_l2 = float(
        np.linalg.norm(sem_samples - fitted_reference)
        / max(np.linalg.norm(sem_samples), np.linalg.norm(fitted_reference), 1.0e-300)
    )
    correlation = float(np.corrcoef(sem_samples, reference_samples)[0, 1])
    return correlation, scale, fitted_relative_l2


def _earliest_pml_return_s(query_xyz_m: np.ndarray) -> float:
    element_x_m = config.lx / config.nx_elements
    element_y_m = config.ly / config.ny_elements
    element_z_m = config.lz / config.nz_elements
    source_depth_m = 0.0 if config.source_z_m is None else config.source_z_m
    source_xyz_m = np.array(
        [config.source_x_m, config.source_y_m, source_depth_m], dtype=np.float64
    )
    pml_planes = (
        (0, config.pml_thickness["xmin"] * element_x_m),
        (0, config.lx - config.pml_thickness["xmax"] * element_x_m),
        (1, config.pml_thickness["ymin"] * element_y_m),
        (1, config.ly - config.pml_thickness["ymax"] * element_y_m),
        (2, config.lz - config.pml_thickness["zmax"] * element_z_m),
    )
    path_lengths_m = []
    for axis, plane_m in pml_planes:
        mirrored_source = source_xyz_m.copy()
        mirrored_source[axis] = 2.0 * plane_m - mirrored_source[axis]
        path_lengths_m.append(float(np.linalg.norm(query_xyz_m - mirrored_source)))
    return min(path_lengths_m) / float(config.vp_m_s(0.0, 0.0, 0.0))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare large-halfspace displacement with the Johnson reference"
    )
    parser.add_argument(
        "--force-direction",
        choices=("all", "x", "y", "z"),
        default="all",
        help="Restrict metrics to one point-force direction",
    )
    parser.add_argument(
        "--surface-reference-depth-m",
        type=float,
        default=1.0,
        help="Positive Johnson source depth used for a strict SEM surface source",
    )
    parser.add_argument("--reference-initial-refinement", type=int, default=16)
    parser.add_argument("--reference-max-refinement", type=int, default=1024)
    parser.add_argument("--reference-tolerance", type=float, default=0.002)
    args = parser.parse_args()
    if args.surface_reference_depth_m <= 0.0:
        parser.error("--surface-reference-depth-m must be positive")
    if (
        args.reference_initial_refinement < 1
        or args.reference_max_refinement < 2 * args.reference_initial_refinement
    ):
        parser.error("Reference refinement range must contain at least two levels")
    if not np.isfinite(args.reference_tolerance) or args.reference_tolerance <= 0.0:
        parser.error("--reference-tolerance must be positive and finite")

    source_depth_m = 0.0 if config.source_z_m is None else config.source_z_m
    sem_source_xyz_m = np.array(
        [config.source_x_m, config.source_y_m, source_depth_m], dtype=np.float64
    )
    rows: list[dict[str, float | str]] = []
    with h5py.File(CASE_DIR / "config.h5", "r") as config_file:
        source_attributes = config_file["source"].attrs
        preprocessed_source_xyz_m = np.array(
            [source_attributes["x"], source_attributes["y"], source_attributes["z"]]
        )
        if not np.allclose(preprocessed_source_xyz_m, sem_source_xyz_m):
            raise ValueError(
                f"preprocessed source {preprocessed_source_xyz_m} does not match "
                f"config.py {sem_source_xyz_m}"
            )
        if "source/force_vector" in config_file:
            force_vector = np.asarray(
                config_file["source/force_vector"], dtype=np.float64
            ).reshape(3)
        else:
            force_vector = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        stf_time_s = np.asarray(config_file["source/stf_t"], dtype=np.float64)
        stf_values = np.asarray(config_file["source/stf_values"], dtype=np.float64)

    for offset_m, end_time_s in zip(
        config.validation_offsets_m, config.validation_end_times_s, strict=True
    ):
        for depth_m in config.validation_depths_m:
            query_xyz_m = np.array(
                [config.source_x_m + offset_m, config.source_y_m, depth_m], dtype=np.float64
            )
            time_s, sem_displacement = load_station_displacement(CASE_DIR, query_xyz_m)
            if query_xyz_m[2] != 0.0:
                raise ValueError("Johnson reference requires a surface receiver")
            reference_source_xyz_m = sem_source_xyz_m.copy()
            if reference_source_xyz_m[2] <= 0.0:
                reference_source_xyz_m[2] = args.surface_reference_depth_m

            def evaluate_reference(refinement):
                return sampled_displacement(
                    vp=float(config.vp_m_s(*query_xyz_m)),
                    vs=float(config.vs_m_s(*query_xyz_m)),
                    density=float(config.density_kg_m3(*query_xyz_m)),
                    source_xyz=reference_source_xyz_m,
                    receiver_xyz=query_xyz_m,
                    time_s=time_s,
                    stf_time_s=stf_time_s,
                    stf_values=stf_values,
                    refinement=refinement,
                )

            reference_displacement, reference_refinement, reference_change = (
                converged_displacement(
                    evaluate_reference,
                    time_s,
                    end_time_s,
                    initial_refinement=args.reference_initial_refinement,
                    max_refinement=args.reference_max_refinement,
                    tolerance=args.reference_tolerance,
                )
            )
            sem_displacement = np.asarray(sem_displacement)
            if sem_displacement.ndim == 2 and reference_displacement.ndim == 3:
                reference_displacement = project_green_tensor(reference_displacement, force_vector)
            elif args.force_direction != "all":
                force_direction_index = FORCE_DIRECTION_INDEX[args.force_direction]
                reference_displacement = reference_displacement[:, :, force_direction_index]
                sem_displacement = sem_displacement[:, :, force_direction_index]
            correlation, scale, fitted_relative_l2 = _metrics(
                time_s, reference_displacement, sem_displacement, end_time_s
            )
            row = {
                "force_direction": args.force_direction,
                "offset_m": offset_m,
                "depth_m": depth_m,
                "end_time_s": end_time_s,
                "earliest_pml_return_s": _earliest_pml_return_s(query_xyz_m),
                "correlation": correlation,
                "scale": scale,
                "fitted_relative_l2": fitted_relative_l2,
                "reference_dt_s": float(time_s[1] - time_s[0]) / reference_refinement,
                "reference_relative_change": reference_change,
            }
            rows.append(row)
            print(
                f"force={args.force_direction} offset={offset_m / 1000:g} km "
                f"depth={depth_m / 1000:g} km "
                f"corr={correlation:.6f} scale={scale:.6f} "
                f"fitted_l2={fitted_relative_l2:.6f}"
            )

    output_path = CASE_DIR / "log/lamb_distance_depth.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output_path}")

    passed = all(
        row["correlation"] >= 0.95
        and row["fitted_relative_l2"] <= 0.30
        and 0.8 <= row["scale"] <= 1.2
        for row in rows
    )
    print(f"All {len(rows)} points with converged reference: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
