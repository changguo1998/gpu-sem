#!/usr/bin/env python3
"""Multi-point SEM station vs analytic Lamb reference comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = (_SCRIPT_DIR / "../../..").resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from examples._shared.sem_output import load_station_output, read_source_info  # noqa: E402

sys.path.insert(0, str(_SCRIPT_DIR))
from reference import compute_reference_result  # noqa: E402


def compute_rel_l2(sem: np.ndarray, ref: np.ndarray) -> float:
    norm_ref = float(np.linalg.norm(ref.ravel()))
    if norm_ref <= 1.0e-30:
        return float("nan")
    return float(np.linalg.norm((sem - ref).ravel()) / norm_ref)


def compute_correlation(sem: np.ndarray, ref: np.ndarray) -> float:
    sem_flat = sem.ravel()
    ref_flat = ref.ravel()
    if np.std(sem_flat) <= 1.0e-30 or np.std(ref_flat) <= 1.0e-30:
        return float("nan")
    return float(np.corrcoef(sem_flat, ref_flat)[0, 1])


def compute_best_fit(sem: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    sem_flat = sem.ravel()
    ref_flat = ref.ravel()
    scale = float(np.dot(ref_flat, sem_flat) / (np.dot(sem_flat, sem_flat) + 1.0e-30))
    scaled_sem = sem * scale
    return scale, compute_rel_l2(scaled_sem, ref), compute_correlation(scaled_sem, ref)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-point SEM vs Lamb reference comparison")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="SEM output dir")
    parser.add_argument("--n-points", type=int, default=10, help="Max number of stations")
    parser.add_argument("--output", default="multi_comparison.npz", help="Output NPZ file")
    parser.add_argument("--source-depth-m", type=float, default=278.0)
    parser.add_argument("--early-end-s", type=float, default=2.0)
    args = parser.parse_args(argv)

    case_dir = args.output_dir.resolve().parent
    source_info = read_source_info(case_dir / "config.h5")
    sem_source = source_info["source_xyz_m"]
    station_data = load_station_output(args.output_dir)
    time_s = station_data["time_s"]
    positions = station_data["coords"][: args.n_points]
    names = station_data["names"][: args.n_points]
    displacements = np.asarray(
        station_data["displacement"][:, : args.n_points, :], dtype=np.float64
    )

    results = []
    for idx, (name, pos) in enumerate(zip(names, positions)):
        sem_disp = displacements[:, idx, :]
        ref_result = compute_reference_result(
            case_dir=case_dir,
            source_xyz_m=pos.astype(np.float64),
            receiver_xyz_m=sem_source.astype(np.float64),
            quantity="displacement",
            receiver_tolerance_m=1000.0,
            model_relative_tolerance=0.1,
            source_depth_m=args.source_depth_m,
            n_quad_pts=32,
            n_seg=12,
        )
        ref_disp = ref_result["displacement"]
        n_cmp = min(len(sem_disp), len(ref_disp))
        scale, rel_l2, corr = compute_best_fit(sem_disp[:n_cmp], ref_disp[:n_cmp])
        early_mask = time_s[:n_cmp] < args.early_end_s
        early_scale, early_rel_l2, early_corr = compute_best_fit(
            sem_disp[:n_cmp][early_mask], ref_disp[:n_cmp][early_mask]
        )
        print(
            f"Station {name} {pos}: full scale={scale:.4f} rel_l2={rel_l2:.4f} corr={corr:.4f} | "
            f"0-{args.early_end_s:g}s scale={early_scale:.4f} rel_l2={early_rel_l2:.4f} corr={early_corr:.4f}"
        )
        results.append(
            {
                "position": pos,
                "scale": scale,
                "rel_l2": rel_l2,
                "correlation": corr,
                "early_scale": early_scale,
                "early_rel_l2": early_rel_l2,
                "early_correlation": early_corr,
            }
        )

    np.savez(
        args.output,
        positions=np.array([r["position"] for r in results]),
        scales=np.array([r["scale"] for r in results]),
        rel_l2=np.array([r["rel_l2"] for r in results]),
        correlation=np.array([r["correlation"] for r in results]),
        early_scales=np.array([r["early_scale"] for r in results]),
        early_rel_l2=np.array([r["early_rel_l2"] for r in results]),
        early_correlation=np.array([r["early_correlation"] for r in results]),
    )
    print(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
