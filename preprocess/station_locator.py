"""Station locator — find containing elements and precompute interpolation/gradient weights.

Continuous fields (displacement, velocity, acceleration) bind deterministically to
the containing element with the smallest global cell ID. Strain creates one entry
per containing element so discontinuities across welded material interfaces and
element boundaries are preserved without smoothing.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from preprocess.gll_geometry import gll_quadrature_points
from preprocess.source_locator import (
    _get_element_corners,
    _lagrange_basis_at,
    _linear_shape_derivs_loc,
    _newton_find_xi,
    compute_source_weights,
)


def _lagrange_deriv_at(xi_eval: float, nodes: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Evaluate 1-D Lagrange basis derivatives l'_i(xi_eval) without 0/0 singularities."""
    count = len(nodes)
    derivatives = np.zeros(count, dtype=np.float64)
    for i in range(count):
        total = 0.0
        for m in range(count):
            if m == i:
                continue
            product = 1.0 / (nodes[i] - nodes[m])
            for k in range(count):
                if k == i or k == m:
                    continue
                product *= (xi_eval - nodes[k]) / (nodes[i] - nodes[k])
            total += product
        derivatives[i] = total
    return derivatives


def compute_gradient_weights(
    xi_vec: npt.NDArray[np.float64],
    corners: npt.NDArray[np.float64],
    gll_points: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute physical gradient weights dphi_n/dx_a at natural coords (xi, eta, zeta).

    Args:
        xi_vec: [3] clamped natural coordinates in [-1, 1]^3.
        corners: [8, 3] physical hex corner coordinates in GMSH ordering.
        gll_points: [NGLL] 1-D GLL quadrature nodes.

    Returns:
        [NGLL^3, 3] array where entry [n, a] = d(phi_n) / d(x_a).
    """
    xi_val, eta_val, zeta_val = float(xi_vec[0]), float(xi_vec[1]), float(xi_vec[2])
    lx = _lagrange_basis_at(xi_val, gll_points)
    ly = _lagrange_basis_at(eta_val, gll_points)
    lz = _lagrange_basis_at(zeta_val, gll_points)
    dlx = _lagrange_deriv_at(xi_val, gll_points)
    dly = _lagrange_deriv_at(eta_val, gll_points)
    dlz = _lagrange_deriv_at(zeta_val, gll_points)

    ngll = len(gll_points)
    dphi_dxi = (
        dlx[:, np.newaxis, np.newaxis]
        * ly[np.newaxis, :, np.newaxis]
        * lz[np.newaxis, np.newaxis, :]
    )
    dphi_deta = (
        lx[:, np.newaxis, np.newaxis]
        * dly[np.newaxis, :, np.newaxis]
        * lz[np.newaxis, np.newaxis, :]
    )
    dphi_dzeta = (
        lx[:, np.newaxis, np.newaxis]
        * ly[np.newaxis, :, np.newaxis]
        * dlz[np.newaxis, np.newaxis, :]
    )
    dphi_ref = np.stack([dphi_dxi, dphi_deta, dphi_dzeta], axis=-1).reshape(ngll**3, 3)

    # x_a(xi) = sum_b N_b(xi) * corners[b, a] => dx_a/dxi_m = (corners.T @ dN)[a, m]
    _, shape_derivs = _linear_shape_derivs_loc(xi_val, eta_val, zeta_val)
    jacobian_phys = corners.T @ shape_derivs
    inv_jacobian = np.linalg.inv(jacobian_phys)  # inv_jacobian[m, a] = dxi_m / dx_a
    return dphi_ref @ inv_jacobian


def locate_stations(
    stations: list[dict],
    gll_coords: npt.NDArray[np.float64],
    vp: npt.NDArray[np.float64],
    vs: npt.NDArray[np.float64],
    density: npt.NDArray[np.float64],
    polynomial_order: int,
    is_pml: npt.NDArray[np.bool_] | None = None,
) -> dict:
    """Locate all stations and precompute canonical and multi-side strain weights.

    Args:
        stations: List of validated station dicts with name, x_m, y_m, z_m, allow_pml.
        gll_coords: [n_cell, NGLL, NGLL, NGLL, 3] physical GLL node coordinates.
        vp: [n_cell, NGLL, NGLL, NGLL] P-wave velocity in m/s.
        vs: [n_cell, NGLL, NGLL, NGLL] S-wave velocity in m/s.
        density: [n_cell, NGLL, NGLL, NGLL] density in kg/m^3.
        polynomial_order: SEM polynomial order N.
        is_pml: Optional [n_cell] boolean PML element mask.

    Returns:
        Dict of numpy arrays matching the config.h5:/output/stations schema.
    """
    ngll = int(polynomial_order) + 1
    n_node = ngll**3
    gll_points = gll_quadrature_points(int(polynomial_order))
    n_stations = len(stations)

    if n_stations == 0:
        return {
            "names": [],
            "coords": np.zeros((0, 3), dtype=np.float64),
            "allow_pml": np.zeros((0,), dtype=np.int8),
            "canonical_cell_ids": np.zeros((0,), dtype=np.int64),
            "canonical_xi": np.zeros((0, 3), dtype=np.float64),
            "canonical_weights": np.zeros((0, n_node), dtype=np.float64),
            "strain_station_index": np.zeros((0,), dtype=np.int32),
            "strain_cell_ids": np.zeros((0,), dtype=np.int64),
            "strain_xi": np.zeros((0, 3), dtype=np.float64),
            "strain_weights": np.zeros((0, n_node), dtype=np.float64),
            "strain_grad_weights": np.zeros((0, n_node, 3), dtype=np.float64),
            "strain_cell_centroids": np.zeros((0, 3), dtype=np.float64),
            "strain_vp_m_s": np.zeros((0,), dtype=np.float64),
            "strain_vs_m_s": np.zeros((0,), dtype=np.float64),
            "strain_density_kg_m3": np.zeros((0,), dtype=np.float64),
            "n_stations": 0,
            "n_strain_entries": 0,
            "n_node": n_node,
        }

    # Precompute per-element AABBs once across the whole mesh.
    x_min = gll_coords[..., 0].min(axis=(1, 2, 3))
    x_max = gll_coords[..., 0].max(axis=(1, 2, 3))
    y_min = gll_coords[..., 1].min(axis=(1, 2, 3))
    y_max = gll_coords[..., 1].max(axis=(1, 2, 3))
    z_min = gll_coords[..., 2].min(axis=(1, 2, 3))
    z_max = gll_coords[..., 2].max(axis=(1, 2, 3))
    domain_span = float(
        max(
            np.max(x_max) - np.min(x_min),
            np.max(y_max) - np.min(y_min),
            np.max(z_max) - np.min(z_min),
            1.0,
        )
    )
    aabb_margin = 1.0e-8 * domain_span

    names: list[str] = []
    station_coords = np.zeros((n_stations, 3), dtype=np.float64)
    allow_pml_arr = np.zeros((n_stations,), dtype=np.int8)
    canonical_cell_ids = np.zeros((n_stations,), dtype=np.int64)
    canonical_xi = np.zeros((n_stations, 3), dtype=np.float64)
    canonical_weights = np.zeros((n_stations, n_node), dtype=np.float64)

    strain_station_index: list[int] = []
    strain_cell_ids: list[int] = []
    strain_xi: list[npt.NDArray[np.float64]] = []
    strain_weights: list[npt.NDArray[np.float64]] = []
    strain_grad_weights: list[npt.NDArray[np.float64]] = []
    strain_cell_centroids: list[npt.NDArray[np.float64]] = []
    strain_vp: list[float] = []
    strain_vs: list[float] = []
    strain_density: list[float] = []

    for station_idx, station in enumerate(stations):
        name = str(station["name"])
        target = np.array(
            [float(station["x_m"]), float(station["y_m"]), float(station["z_m"])], dtype=np.float64
        )
        allow_pml = bool(station.get("allow_pml", False))
        names.append(name)
        station_coords[station_idx] = target
        allow_pml_arr[station_idx] = np.int8(1 if allow_pml else 0)

        mask = (
            (x_min - aabb_margin <= target[0])
            & (target[0] <= x_max + aabb_margin)
            & (y_min - aabb_margin <= target[1])
            & (target[1] <= y_max + aabb_margin)
            & (z_min - aabb_margin <= target[2])
            & (target[2] <= z_max + aabb_margin)
        )
        if is_pml is not None and not allow_pml:
            mask &= ~np.asarray(is_pml, dtype=bool)
        candidate_ids = np.flatnonzero(mask)

        containing: list[tuple[int, npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
        for cell_id in candidate_ids:
            cell_index = int(cell_id)
            corners = _get_element_corners(gll_coords, cell_index, ngll)
            xi_vec = _newton_find_xi(target, corners)
            if xi_vec is None:
                continue
            xi_clamped = np.clip(xi_vec, -1.0, 1.0)
            containing.append((cell_index, xi_clamped, corners))

        if not containing:
            raise ValueError(
                f"Station '{name}' at ({target[0]}, {target[1]}, {target[2]}) was not found in "
                f"any allowed element (allow_pml={allow_pml})."
            )

        containing.sort(key=lambda entry: entry[0])

        # Continuous fields bind deterministically to smallest global_cell_id.
        canon_cell, canon_xi, _canon_corners = containing[0]
        canonical_cell_ids[station_idx] = canon_cell
        canonical_xi[station_idx] = canon_xi
        canonical_weights[station_idx] = compute_source_weights(canon_xi, gll_points).reshape(-1)

        # Strain keeps one entry per containing element to preserve interface jumps.
        for cell_index, xi_clamped, corners in containing:
            weights_3d = compute_source_weights(xi_clamped, gll_points)
            grad_weights = compute_gradient_weights(xi_clamped, corners, gll_points)
            centroid = np.mean(corners, axis=0)
            strain_station_index.append(station_idx)
            strain_cell_ids.append(cell_index)
            strain_xi.append(xi_clamped)
            strain_weights.append(weights_3d.reshape(-1))
            strain_grad_weights.append(grad_weights)
            strain_cell_centroids.append(centroid)
            strain_vp.append(float(np.sum(weights_3d * vp[cell_index])))
            strain_vs.append(float(np.sum(weights_3d * vs[cell_index])))
            strain_density.append(float(np.sum(weights_3d * density[cell_index])))

    return {
        "names": names,
        "coords": station_coords,
        "allow_pml": allow_pml_arr,
        "canonical_cell_ids": canonical_cell_ids,
        "canonical_xi": canonical_xi,
        "canonical_weights": canonical_weights,
        "strain_station_index": np.asarray(strain_station_index, dtype=np.int32),
        "strain_cell_ids": np.asarray(strain_cell_ids, dtype=np.int64),
        "strain_xi": np.asarray(strain_xi, dtype=np.float64),
        "strain_weights": np.asarray(strain_weights, dtype=np.float64),
        "strain_grad_weights": np.asarray(strain_grad_weights, dtype=np.float64),
        "strain_cell_centroids": np.asarray(strain_cell_centroids, dtype=np.float64),
        "strain_vp_m_s": np.asarray(strain_vp, dtype=np.float64),
        "strain_vs_m_s": np.asarray(strain_vs, dtype=np.float64),
        "strain_density_kg_m3": np.asarray(strain_density, dtype=np.float64),
        "n_stations": n_stations,
        "n_strain_entries": len(strain_cell_ids),
        "n_node": n_node,
    }
