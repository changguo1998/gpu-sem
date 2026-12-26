#!/usr/bin/env python3
"""Compare analytic reference output with SEM station or wavefield output."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = (_SCRIPT_DIR / "../../..").resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from examples._shared.sem_output import (  # noqa: E402
    find_station_index,
    load_station_output,
    load_wavefield_at_points,
    project_green_tensor,
    read_source_info,
)

_COMPONENT_INDEX = {"x": 0, "y": 1, "z": 2}
_FORCE_DIRECTIONS = ("x", "y", "z")


def _as_vector(values: list[float], name: str) -> npt.NDArray[np.float64]:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vector.shape}")
    return vector


def _load_reference(path: Path) -> dict[str, npt.NDArray[np.float64]]:
    with np.load(path) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _relative_l2_error(
    reference: npt.NDArray[np.float64], candidate: npt.NDArray[np.float64]
) -> float:
    denominator = float(np.linalg.norm(reference.ravel()))
    numerator = float(np.linalg.norm((candidate - reference).ravel()))
    if denominator <= 0.0:
        return numerator
    return numerator / denominator


def _normalized_relative_l2_error(
    reference: npt.NDArray[np.float64], candidate: npt.NDArray[np.float64]
) -> tuple[float, float]:
    denominator = float(np.dot(candidate.ravel(), candidate.ravel()))
    if denominator <= 0.0:
        return _relative_l2_error(reference, candidate), 0.0
    scale = float(np.dot(reference.ravel(), candidate.ravel()) / denominator)
    return _relative_l2_error(reference, scale * candidate), scale


def _max_abs_error(
    reference: npt.NDArray[np.float64], candidate: npt.NDArray[np.float64]
) -> float:
    return float(np.max(np.abs(candidate - reference)))


def _validate_coordinates(
    reference: dict[str, npt.NDArray[np.float64]],
    source_xyz_m: npt.NDArray[np.float64],
    receiver_xyz_m: npt.NDArray[np.float64],
) -> None:
    if not np.allclose(reference["source_xyz_m"], source_xyz_m):
        raise ValueError(
            f"Reference source {reference['source_xyz_m']} does not match requested source {source_xyz_m}"
        )
    if not np.allclose(reference["receiver_xyz_m"], receiver_xyz_m):
        raise ValueError(
            f"Reference receiver {reference['receiver_xyz_m']} does not match requested receiver {receiver_xyz_m}"
        )


def _infer_case_dir(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    for candidate in (resolved.parent, resolved):
        if (candidate / "config.h5").is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate config.h5 relative to {output_dir}")


def _load_sem_point(
    output_dir: Path, point_xyz_m: npt.NDArray[np.float64], tolerance_m: float
) -> dict[str, npt.NDArray[np.float64] | None]:
    station_path = output_dir / "stations.h5"
    if station_path.is_file():
        station_data = load_station_output(output_dir)
        idx = find_station_index(station_data, point_xyz_m, tolerance_m=tolerance_m)
        return {
            "time": station_data["time_s"],
            "displacement": np.asarray(station_data["displacement"][:, idx, :], dtype=np.float64),
            "velocity": np.asarray(station_data["velocity"][:, idx, :], dtype=np.float64)
            if "velocity" in station_data
            else None,
            "acceleration": np.asarray(station_data["acceleration"][:, idx, :], dtype=np.float64)
            if "acceleration" in station_data
            else None,
        }

    case_dir = _infer_case_dir(output_dir)
    source_info = read_source_info(case_dir / "config.h5")
    steps, _coords, disp = load_wavefield_at_points(
        output_dir, point_xyz_m, field="displacement", max_distance_m=tolerance_m
    )
    time_s = np.asarray(steps, dtype=np.float64) * source_info["solver_dt_s"]
    return {
        "time": time_s,
        "displacement": np.asarray(disp[:, 0, :], dtype=np.float64),
        "velocity": None,
        "acceleration": None,
    }


def _select_series(
    data: npt.NDArray[np.float64], component: str, force_direction: str
) -> npt.NDArray[np.float64]:
    if data.ndim == 2:
        return data[:, _COMPONENT_INDEX[component]]
    return data[:, _COMPONENT_INDEX[component], _COMPONENT_INDEX[force_direction]]


def _write_scalar_csv(
    path: Path,
    time_s: npt.NDArray[np.float64],
    reference_series: npt.NDArray[np.float64],
    sem_series: npt.NDArray[np.float64],
    scaled_sem_series: npt.NDArray[np.float64] | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        header = ["time_s", "reference", "sem", "difference"]
        if scaled_sem_series is not None:
            header += ["scaled_sem", "scaled_difference"]
        writer.writerow(header)
        for index, time_value in enumerate(time_s):
            row = [
                time_value,
                reference_series[index],
                sem_series[index],
                sem_series[index] - reference_series[index],
            ]
            if scaled_sem_series is not None:
                row += [
                    scaled_sem_series[index],
                    scaled_sem_series[index] - reference_series[index],
                ]
            writer.writerow(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare reference output with SEM output.")
    parser.add_argument("output_dir", type=Path, help="Path to SEM output/ directory")
    parser.add_argument("--source", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--receiver", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--quantity", choices=("displacement",), default="displacement")
    parser.add_argument("--reference", type=Path, required=True, help="Reference .npz path")
    parser.add_argument("--output", type=Path, required=True, help="Comparison .npz output path")
    parser.add_argument("--tolerance-m", type=float, default=10.0)
    parser.add_argument("--component", choices=tuple(_COMPONENT_INDEX))
    parser.add_argument("--force-direction", choices=_FORCE_DIRECTIONS, default="z")
    parser.add_argument("--csv-output", type=Path)
    parser.add_argument("--fit-scale", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_xyz_m = _as_vector(args.source, "source")
    receiver_xyz_m = _as_vector(args.receiver, "receiver")
    reference = _load_reference(args.reference)
    _validate_coordinates(reference, source_xyz_m, receiver_xyz_m)

    case_dir = _infer_case_dir(args.output_dir)
    source_info = read_source_info(case_dir / "config.h5")
    sem_source_xyz_m = source_info["source_xyz_m"]
    force_vector = (
        np.asarray(reference["force_vector"], dtype=np.float64)
        if "force_vector" in reference
        else source_info["force_vector"]
    )
    sem_point = _load_sem_point(args.output_dir, source_xyz_m, tolerance_m=args.tolerance_m)
    sem_time = sem_point["time"]
    sem_displacement = sem_point["displacement"]
    if sem_time is None or sem_displacement is None:
        raise RuntimeError("Missing SEM time or displacement data")

    ref_time = np.asarray(reference["time"], dtype=np.float64)
    if sem_time.shape != ref_time.shape or not np.allclose(ref_time, sem_time):
        min_len = min(len(ref_time), len(sem_time))
        if not np.allclose(ref_time[:min_len], sem_time[:min_len]):
            raise ValueError("Reference and SEM time axes do not match")
        ref_time = ref_time[:min_len]
        sem_time = sem_time[:min_len]
        sem_displacement = sem_displacement[:min_len]
        if sem_point["velocity"] is not None:
            sem_point["velocity"] = sem_point["velocity"][:min_len]
        if sem_point["acceleration"] is not None:
            sem_point["acceleration"] = sem_point["acceleration"][:min_len]

    ref_disp = np.asarray(reference["displacement"][: len(ref_time)], dtype=np.float64)
    if ref_disp.ndim == 3 and sem_displacement.ndim == 2:
        ref_disp = project_green_tensor(ref_disp, force_vector)

    dt = float(ref_time[1] - ref_time[0]) if len(ref_time) > 1 else 1.0
    ref_vel = np.gradient(ref_disp, dt, axis=0)
    ref_acc = np.zeros_like(ref_disp)
    if len(ref_disp) >= 3:
        ref_acc[1:-1] = (ref_disp[2:] - 2.0 * ref_disp[1:-1] + ref_disp[:-2]) / (dt * dt)
        ref_acc[0] = ref_acc[1]
        ref_acc[-1] = ref_acc[-2]

    sem_velocity = sem_point["velocity"]
    sem_acceleration = sem_point["acceleration"]
    displacement_difference = sem_displacement - ref_disp

    normalized_rel_l2 = None
    amplitude_scale = None
    scaled_sem_displacement = None
    if args.fit_scale:
        normalized_rel_l2, amplitude_scale = _normalized_relative_l2_error(
            ref_disp, sem_displacement
        )
        scaled_sem_displacement = amplitude_scale * sem_displacement

    output: dict[str, npt.NDArray[np.float64]] = {
        "time": ref_time,
        "source_xyz_m": source_xyz_m,
        "receiver_xyz_m": receiver_xyz_m,
        "sem_source_xyz_m": sem_source_xyz_m,
        "force_vector": force_vector,
        "reference_displacement": ref_disp,
        "sem_displacement": sem_displacement,
        "displacement_difference": displacement_difference,
        "reference_velocity": ref_vel,
        "sem_velocity": sem_velocity if sem_velocity is not None else np.zeros_like(ref_vel),
        "velocity_difference": (
            (sem_velocity - ref_vel) if sem_velocity is not None else np.zeros_like(ref_vel)
        ),
        "reference_acceleration": ref_acc,
        "sem_acceleration": (
            sem_acceleration if sem_acceleration is not None else np.zeros_like(ref_acc)
        ),
        "acceleration_difference": (
            (sem_acceleration - ref_acc)
            if sem_acceleration is not None
            else np.zeros_like(ref_acc)
        ),
    }
    if scaled_sem_displacement is not None and amplitude_scale is not None:
        output["scaled_sem_displacement"] = scaled_sem_displacement
        output["amplitude_scale"] = np.array(amplitude_scale, dtype=np.float64)

    print(f"source_xyz_m     : {source_xyz_m}")
    print(f"receiver_xyz_m   : {receiver_xyz_m}")
    print(f"sem_source_xyz_m : {sem_source_xyz_m}")
    print(f"force_vector     : {force_vector}")
    print(
        "displacement rel_l2/max_abs: "
        f"{_relative_l2_error(ref_disp, sem_displacement):.6e} / "
        f"{_max_abs_error(ref_disp, sem_displacement):.6e}"
    )
    if normalized_rel_l2 is not None and amplitude_scale is not None:
        print(f"best-fit SEM scale          : {amplitude_scale:.6e}")
        print(f"scaled displacement rel_l2  : {normalized_rel_l2:.6e}")

    if args.csv_output is not None:
        if args.component is None:
            raise ValueError("--component is required when --csv-output is set")
        _write_scalar_csv(
            args.csv_output,
            ref_time,
            _select_series(ref_disp, args.component, args.force_direction),
            _select_series(sem_displacement, args.component, args.force_direction),
            _select_series(scaled_sem_displacement, args.component, args.force_direction)
            if scaled_sem_displacement is not None
            else None,
        )
        print(f"Wrote {args.csv_output}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
