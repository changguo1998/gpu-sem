#!/usr/bin/env python3
"""Shared hexahedral mesh generators for SEM examples and tests.

Provides regular, non-uniform rectilinear, and smoothly deformed hexahedral
meshes using GMSH 8-node hexahedron ordering with x-fastest cell numbering
(``ez`` outer, ``ey`` middle, ``ex`` inner), matching ``preprocess`` physical
PML width calculation.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable

import meshio
import numpy as np
import numpy.typing as npt

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tools.gmsh_to_hdf5 import extract_topology, write_topology  # noqa: E402

_HEX_CORNER_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)


def _validate_edge_array(edges: npt.ArrayLike, axis_name: str) -> npt.NDArray[np.float64]:
    array = np.asarray(edges, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{axis_name}_edges must be a 1D array with at least two coordinates")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{axis_name}_edges must contain only finite values")
    if not np.all(np.diff(array) > 0.0):
        raise ValueError(f"{axis_name}_edges must be strictly increasing")
    return array


def _build_hex_cells(
    nx_elements: int, ny_elements: int, nz_elements: int
) -> npt.NDArray[np.int64]:
    nvert_x = nx_elements + 1
    nvert_y = ny_elements + 1
    hex_cells = np.empty((nx_elements * ny_elements * nz_elements, 8), dtype=np.int64)
    cell_index = 0
    for iz in range(nz_elements):
        for iy in range(ny_elements):
            for ix in range(nx_elements):
                v000 = iz * nvert_y * nvert_x + iy * nvert_x + ix
                v100 = v000 + 1
                v110 = iz * nvert_y * nvert_x + (iy + 1) * nvert_x + ix + 1
                v010 = v110 - 1
                v001 = (iz + 1) * nvert_y * nvert_x + iy * nvert_x + ix
                v101 = v001 + 1
                v111 = (iz + 1) * nvert_y * nvert_x + (iy + 1) * nvert_x + ix + 1
                v011 = v111 - 1
                hex_cells[cell_index] = [v000, v100, v110, v010, v001, v101, v111, v011]
                cell_index += 1
    return hex_cells


def create_rectilinear_hex_mesh(
    x_edges: npt.ArrayLike, y_edges: npt.ArrayLike, z_edges: npt.ArrayLike
) -> meshio.Mesh:
    """Create a structured rectilinear hexahedral mesh from 1D edge arrays."""
    x_values = _validate_edge_array(x_edges, "x")
    y_values = _validate_edge_array(y_edges, "y")
    z_values = _validate_edge_array(z_edges, "z")

    grid_z, grid_y, grid_x = np.meshgrid(z_values, y_values, x_values, indexing="ij")
    vertices = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])
    hex_cells = _build_hex_cells(x_values.size - 1, y_values.size - 1, z_values.size - 1)
    cells: list[tuple[str, npt.NDArray[np.int64]]] = [("hexahedron", hex_cells)]
    return meshio.Mesh(vertices, cells)  # type: ignore[arg-type]


def create_regular_hex_mesh(
    nx: int, ny: int, nz: int, lx: float, ly: float, lz: float
) -> meshio.Mesh:
    """Create a regular hexahedral mesh spanning [0, lx] x [0, ly] x [0, lz]."""
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError("Element counts nx, ny, nz must be positive integers")
    if lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
        raise ValueError("Domain lengths lx, ly, lz must be positive")
    return create_rectilinear_hex_mesh(
        np.linspace(0.0, float(lx), int(nx) + 1),
        np.linspace(0.0, float(ly), int(ny) + 1),
        np.linspace(0.0, float(lz), int(nz) + 1),
    )


def create_deformed_hex_mesh(
    nx: int,
    ny: int,
    nz: int,
    lx: float,
    ly: float,
    lz: float,
    deformation_fn: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
) -> meshio.Mesh:
    """Create a smoothly deformed hexahedral mesh with positive element Jacobians."""
    regular_mesh = create_regular_hex_mesh(nx, ny, nz, lx, ly, lz)
    reference_vertices = np.asarray(regular_mesh.points, dtype=np.float64)
    deformed_vertices = np.asarray(deformation_fn(reference_vertices), dtype=np.float64)
    if deformed_vertices.shape != reference_vertices.shape:
        raise ValueError(
            f"deformation_fn returned shape {deformed_vertices.shape}, "
            f"expected {reference_vertices.shape}"
        )
    if not np.all(np.isfinite(deformed_vertices)):
        raise ValueError("deformation_fn produced non-finite vertex coordinates")

    hex_cells = np.asarray(regular_mesh.cells[0].data, dtype=np.int64)
    # Check element Jacobians at all 8 corners (sufficient guard against folded hexes).
    cell_coords = deformed_vertices[hex_cells]  # (n_cell, 8, 3)
    for corner in _HEX_CORNER_SIGNS:
        xi_val, eta_val, zeta_val = corner
        d_shape = np.empty((8, 3), dtype=np.float64)
        for index, (sign_x, sign_y, sign_z) in enumerate(_HEX_CORNER_SIGNS):
            d_shape[index, 0] = (
                0.125 * sign_x * (1.0 + sign_y * eta_val) * (1.0 + sign_z * zeta_val)
            )
            d_shape[index, 1] = (
                0.125 * (1.0 + sign_x * xi_val) * sign_y * (1.0 + sign_z * zeta_val)
            )
            d_shape[index, 2] = 0.125 * (1.0 + sign_x * xi_val) * (1.0 + sign_y * eta_val) * sign_z
        jacobian_matrices = np.einsum("cam,an->cmn", cell_coords, d_shape)
        min_det = float(np.min(np.linalg.det(jacobian_matrices)))
        if min_det <= 0.0:
            raise ValueError(
                f"Deformed mesh has non-positive Jacobian determinant ({min_det:.6e}) "
                f"at reference corner {corner.tolist()}"
            )

    cells: list[tuple[str, npt.NDArray[np.int64]]] = [("hexahedron", hex_cells)]
    return meshio.Mesh(deformed_vertices, cells)  # type: ignore[arg-type]


def main() -> None:
    """Generate model.h5 from config.py in the current working directory."""
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    import config  # type: ignore[import]

    if all(hasattr(config, name) for name in ("x_edges", "y_edges", "z_edges")):
        mesh = create_rectilinear_hex_mesh(config.x_edges, config.y_edges, config.z_edges)
        nx_elements = len(config.x_edges) - 1
        ny_elements = len(config.y_edges) - 1
        nz_elements = len(config.z_edges) - 1
        lx_m = float(config.x_edges[-1] - config.x_edges[0])
        ly_m = float(config.y_edges[-1] - config.y_edges[0])
        lz_m = float(config.z_edges[-1] - config.z_edges[0])
    else:
        nx_elements = int(config.nx_elements)
        ny_elements = int(config.ny_elements)
        nz_elements = int(config.nz_elements)
        lx_m = float(config.lx)
        ly_m = float(config.ly)
        lz_m = float(config.lz)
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
