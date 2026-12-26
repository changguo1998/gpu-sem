#!/usr/bin/env python3
"""Verify non-uniform C-PML physical widths, Stokes accuracy, stability, and 8 fields."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.sem_output import (  # noqa: E402
    load_station_output,
    project_green_tensor,
    read_source_info,
)
from examples._shared.stokes_reference import sampled_stokes_displacement  # noqa: E402


def _load_config(case_dir: Path):
    spec = importlib.util.spec_from_file_location("cpml_nonuniform_config", case_dir / "config.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load config module from {case_dir / 'config.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_pml_widths(case_dir: Path, cfg) -> bool:
    with h5py.File(case_dir / "model.h5", "r") as model_file:
        coords = np.asarray(model_file["field/cell/coords"], dtype=np.float64)
        is_pml = np.asarray(model_file["field/cell/is_pml"], dtype=bool)
        if "field/cell/damping" in model_file:
            damping = np.asarray(model_file["field/cell/damping"], dtype=np.float64)
            if not np.all(np.isfinite(damping)):
                raise ValueError("Non-finite C-PML damping values in model.h5")
            if float(np.max(np.abs(damping[~is_pml]))) > 0.0:
                raise ValueError("Non-zero damping found in interior non-PML cell")

    grid = coords.reshape(cfg.nz_elements, cfg.ny_elements, cfg.nx_elements, -1, 3)
    print("=== non-uniform C-PML physical face widths ===")
    ok = True
    for axis, label in enumerate("xyz"):
        for side in ("min", "max"):
            face = label + side
            count = int(cfg.pml_thickness[face])
            selection = [slice(None)] * 3
            selection[2 - axis] = slice(count) if side == "min" else slice(-count, None)
            measured = float(np.ptp(grid[tuple(selection)][..., axis]))
            expected = float(cfg.EXPECTED_PML_WIDTHS[face])
            match = abs(measured - expected) <= 1.0e-6
            ok = ok and match
            print(
                f"  {face}: count={count} width={measured:.2f} m (expected {expected:.2f} m) {'PASS' if match else 'FAIL'}"
            )
    return ok


def validate_case(case_dir: Path) -> int:
    cfg = _load_config(case_dir)
    all_passed = _check_pml_widths(case_dir, cfg)

    source_info = read_source_info(case_dir / "config.h5")
    station_data = load_station_output(case_dir / "output")
    time_s = np.asarray(station_data["time_s"], dtype=np.float64)
    disp = np.asarray(station_data["displacement"], dtype=np.float64)
    names = station_data["names"]
    coords = np.asarray(station_data["coords"], dtype=np.float64)

    for field_name in (
        "displacement",
        "velocity",
        "acceleration",
        "strain",
        "stress",
        "rotation",
        "divergence",
        "pressure",
    ):
        if not np.all(np.isfinite(station_data[field_name])):
            raise ValueError(f"Non-finite values in station field {field_name}")

    vp_m_s = float(cfg.vp_m_s(0.0, 0.0, 0.0))
    vs_m_s = float(cfg.vs_m_s(0.0, 0.0, 0.0))
    density_kg_m3 = float(cfg.density_kg_m3(0.0, 0.0, 0.0))
    shear_modulus_pa = density_kg_m3 * vs_m_s**2
    lambda_pa = density_kg_m3 * vp_m_s**2 - 2.0 * shear_modulus_pa

    direct_mask = time_s <= 8.0
    late_mask = time_s >= 12.0
    mid_late_mask = (time_s >= 12.0) & (time_s < 16.0)
    tail_mask = time_s >= 16.0

    print("=== Stokes direct-wave accuracy (0-8 s) & long-time stability (12-20 s) ===")
    for idx, (name, receiver_xyz) in enumerate(zip(names, coords)):
        green_tensor = sampled_stokes_displacement(
            receiver_xyz,
            source_info["source_xyz_m"],
            vp_m_s,
            vs_m_s,
            density_kg_m3,
            time_s,
            source_info["stf_time_s"],
            source_info["stf_values"],
            refinement=8,
        )
        ref_disp = project_green_tensor(green_tensor, source_info["force_vector"])
        sem_direct = disp[direct_mask, idx, :].ravel()
        ref_direct = ref_disp[direct_mask].ravel()
        scale = float(np.dot(sem_direct, ref_direct) / np.dot(ref_direct, ref_direct))
        fitted_l2 = float(
            np.linalg.norm(sem_direct - scale * ref_direct)
            / max(np.linalg.norm(sem_direct), np.linalg.norm(scale * ref_direct), 1.0e-300)
        )
        corr = float(np.corrcoef(sem_direct, ref_direct)[0, 1])
        direct_peak = float(np.max(np.abs(disp[direct_mask, idx, :])))
        late_peak = float(np.max(np.abs(disp[late_mask, idx, :])))
        late_ratio = late_peak / max(direct_peak, 1.0e-300)
        mid_rms = float(np.sqrt(np.mean(disp[mid_late_mask, idx, :] ** 2)))
        tail_rms = float(np.sqrt(np.mean(disp[tail_mask, idx, :] ** 2)))
        stable = tail_rms <= 1.05 * mid_rms + 1.0e-12 * direct_peak
        ok = (
            corr >= 0.98
            and 0.90 <= scale <= 1.10
            and fitted_l2 <= 0.10
            and late_ratio < 0.02
            and stable
        )
        all_passed = all_passed and ok
        print(
            f"  {name:>10}: corr={corr:.5f} scale={scale:.4f} l2={fitted_l2:.4f} "
            f"late/peak={late_ratio:.3e} tail/mid={tail_rms / max(mid_rms, 1.0e-300):.3f} "
            f"{'PASS' if ok else 'FAIL'}"
        )

    # Elastic constitutive checks across all 8 fields.
    strain = np.asarray(station_data["strain"], dtype=np.float64)
    stress = np.asarray(station_data["stress"], dtype=np.float64)
    div = np.asarray(station_data["divergence"], dtype=np.float64).reshape(strain.shape[:2])
    pressure = np.asarray(station_data["pressure"], dtype=np.float64).reshape(strain.shape[:2])
    expected_stress = np.empty_like(stress)
    expected_stress[..., 0] = lambda_pa * div + 2.0 * shear_modulus_pa * strain[..., 0]
    expected_stress[..., 1] = lambda_pa * div + 2.0 * shear_modulus_pa * strain[..., 1]
    expected_stress[..., 2] = lambda_pa * div + 2.0 * shear_modulus_pa * strain[..., 2]
    expected_stress[..., 3] = 2.0 * shear_modulus_pa * strain[..., 3]
    expected_stress[..., 4] = 2.0 * shear_modulus_pa * strain[..., 4]
    expected_stress[..., 5] = 2.0 * shear_modulus_pa * strain[..., 5]
    expected_pressure = -(stress[..., 0] + stress[..., 1] + stress[..., 2]) / 3.0
    stress_err = float(
        np.linalg.norm(stress - expected_stress) / max(np.linalg.norm(expected_stress), 1.0e-300)
    )
    pressure_err = float(
        np.linalg.norm(pressure - expected_pressure)
        / max(np.linalg.norm(expected_pressure), 1.0e-300)
    )
    ok_const = stress_err <= 1.0e-5 and pressure_err <= 1.0e-5
    all_passed = all_passed and ok_const
    print(
        f"=== constitutive checks: stress_err={stress_err:.3e} pressure_err={pressure_err:.3e} "
        f"{'PASS' if ok_const else 'FAIL'} ==="
    )
    print(f"VERDICT: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    return validate_case(args.case_dir)


if __name__ == "__main__":
    raise SystemExit(main())
