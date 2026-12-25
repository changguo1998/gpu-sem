#!/usr/bin/env python3
"""Generate a regular hexahedral mesh and write model.h5.

Mesh dimensions (nx_elements, ny_elements, nz_elements, lx, ly, lz) are read
from config.py in the same directory.

Usage:
    python examples/canonical/halfspace/mesh_gen.py
"""

from __future__ import annotations

import os
import sys

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from examples._shared.mesh_gen import create_regular_hex_mesh  # noqa: E402
from tools.gmsh_to_hdf5 import extract_topology, write_topology  # noqa: E402

_example_dir = os.path.dirname(os.path.abspath(__file__))
if _example_dir not in sys.path:
    sys.path.insert(0, _example_dir)
import config  # noqa: E402  # type: ignore[import]

__all__ = ["create_regular_hex_mesh", "main"]


def main() -> None:
    nx_elements = config.nx_elements
    ny_elements = config.ny_elements
    nz_elements = config.nz_elements
    lx_m = config.lx
    ly_m = config.ly
    lz_m = config.lz

    mesh = create_regular_hex_mesh(nx_elements, ny_elements, nz_elements, lx_m, ly_m, lz_m)
    topology = extract_topology(mesh)
    write_topology("model.h5", topology)
    print("[mesh_gen] Wrote model.h5")
    print(
        f"            Elements: {nx_elements * ny_elements * nz_elements} ({nx_elements}×{ny_elements}×{nz_elements})"
    )
    print(f"            Vertices: {topology['vertex_to_coord'].shape[0]}")
    print(f"            Domain:   {lx_m}×{ly_m}×{lz_m} m")


if __name__ == "__main__":
    main()
