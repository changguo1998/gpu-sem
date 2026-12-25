#!/usr/bin/env python3
"""Compare grazing C-PML domain against expanded reference domain on matched stations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.sem_output import load_station_output  # noqa: E402

REFLECTION_RATIO_LIMIT = 0.05


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grazing_output", type=Path)
    parser.add_argument("expanded_output", type=Path)
    parser.add_argument("--max-reflection-ratio", type=float, default=REFLECTION_RATIO_LIMIT)
    args = parser.parse_args()

    grazing = load_station_output(args.grazing_output)
    expanded = load_station_output(args.expanded_output)

    if grazing["names"] != expanded["names"]:
        raise ValueError(f"Station names differ: {grazing['names']} vs {expanded['names']}")
    if not np.allclose(grazing["time_s"], expanded["time_s"], rtol=0.0, atol=1.0e-12):
        raise ValueError("Station time axes differ between grazing and expanded runs")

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
        if field_name in grazing and not np.all(np.isfinite(grazing[field_name])):
            raise ValueError(f"Non-finite values in grazing field {field_name}")
        if field_name in expanded and not np.all(np.isfinite(expanded[field_name])):
            raise ValueError(f"Non-finite values in expanded field {field_name}")

    grazing_disp = np.asarray(grazing["displacement"], dtype=np.float64)
    expanded_disp = np.asarray(expanded["displacement"], dtype=np.float64)

    print(f"{'station':>12} {'ref_l2':>12} {'diff_l2':>12} {'refl_ratio':>12}")
    ratios = []
    for index, name in enumerate(grazing["names"]):
        ref_norm = float(np.linalg.norm(expanded_disp[:, index, :]))
        diff_norm = float(np.linalg.norm(grazing_disp[:, index, :] - expanded_disp[:, index, :]))
        ratio = diff_norm / max(ref_norm, 1.0e-300)
        ratios.append(ratio)
        print(f"{name:>12} {ref_norm:12.4e} {diff_norm:12.4e} {ratio:12.6f}")

    global_ratio = float(
        np.linalg.norm(grazing_disp - expanded_disp) / max(np.linalg.norm(expanded_disp), 1.0e-300)
    )
    max_ratio = max(ratios)
    passed = max_ratio <= args.max_reflection_ratio
    print(
        f"GLOBAL refl_ratio={global_ratio:.6f} max_station={max_ratio:.6f} "
        f"limit={args.max_reflection_ratio:.3f} VERDICT: {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
