#!/usr/bin/env python3
"""Multi-point SEM station vs PyFK reference comparison for shallow-source layered model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = (_SCRIPT_DIR / "../../..").resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from examples._shared.sem_output import (  # noqa: E402
    load_station_output,
    project_green_tensor,
    read_source_info,
)

sys.path.insert(0, str(_SCRIPT_DIR))
from reference import _read_time_and_stf, compute_green_tensor  # noqa: E402


def compute_rel_l2(sem: np.ndarray, ref: np.ndarray) -> float:
    norm_ref = float(np.linalg.norm(ref.ravel()))
    if norm_ref <= 1e-30:
        return float("nan")
    return float(np.linalg.norm((sem - ref).ravel()) / norm_ref)


def compute_correlation(sem: np.ndarray, ref: np.ndarray) -> float:
    s = sem.ravel()
    r = ref.ravel()
    if np.std(s) <= 1e-30 or np.std(r) <= 1e-30:
        return float("nan")
    return float(np.corrcoef(s, r)[0, 1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-point SEM vs PyFK comparison")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="SEM output dir")
    parser.add_argument("--n-points", type=int, default=10, help="Max number of stations")
    parser.add_argument("--output", default="multi_comparison.npz", help="Output NPZ file")
    parser.add_argument("--source-depth-m", type=float, default=100.0, help="PyFK source depth")
    args = parser.parse_args(argv)

    case_dir = args.output_dir.resolve().parent
    source_info = read_source_info(case_dir / "config.h5")
    sem_source = source_info["source_xyz_m"]
    force_vector = source_info["force_vector"]
    time, output_dt_s, source_values = _read_time_and_stf(case_dir)

    station_data = load_station_output(args.output_dir)
    positions = station_data["coords"][: args.n_points]
    names = station_data["names"][: args.n_points]
    displacements = np.asarray(
        station_data["displacement"][:, : args.n_points, :], dtype=np.float64
    )

    pyfk_source = sem_source.copy()
    pyfk_source[2] = max(pyfk_source[2], args.source_depth_m)

    results = []
    for idx, (name, pos) in enumerate(zip(names, positions)):
        sem_disp = displacements[:, idx, :]
        greens_step = compute_green_tensor(
            source_xyz_m=pyfk_source, receiver_xyz_m=pos.astype(np.float64), time=time
        )
        nt = greens_step.shape[0]
        ref_tensor = np.zeros_like(greens_step)
        for i in range(3):
            for j in range(3):
                full = np.convolve(greens_step[:, i, j], source_values, mode="full") * output_dt_s
                ref_tensor[:, i, j] = full[:nt]
        ref_disp = project_green_tensor(ref_tensor, force_vector)
        n_cmp = min(len(sem_disp), len(ref_disp))
        sem_flat = sem_disp[:n_cmp].ravel()
        ref_flat = ref_disp[:n_cmp].ravel()
        scale = float(np.dot(ref_flat, sem_flat) / (np.dot(sem_flat, sem_flat) + 1e-30))
        scaled_sem = sem_disp[:n_cmp] * scale
        rel_l2 = compute_rel_l2(scaled_sem, ref_disp[:n_cmp])
        corr = compute_correlation(scaled_sem, ref_disp[:n_cmp])
        print(f"Station {name} {pos}: scale={scale:.4e}, rel_l2={rel_l2:.4f}, corr={corr:.4f}")
        results.append({"position": pos, "scale": scale, "rel_l2": rel_l2, "correlation": corr})

    np.savez(
        args.output,
        positions=np.array([r["position"] for r in results]),
        scales=np.array([r["scale"] for r in results]),
        rel_l2=np.array([r["rel_l2"] for r in results]),
        correlation=np.array([r["correlation"] for r in results]),
    )
    print(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
