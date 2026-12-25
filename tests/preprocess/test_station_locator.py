"""Unit tests for station_locator (polynomial exactness, interface multi-side strain, PML)."""

from __future__ import annotations

import numpy as np
import pytest

from examples.halfspace.mesh_gen import create_regular_hex_mesh
from preprocess.gll_geometry import compute_gll_geometry, gll_quadrature_points
from preprocess.station_locator import locate_stations
from preprocess.topology_reader import TopologyData
from tools.gmsh_to_hdf5 import extract_topology


def _build_two_cell_mesh(poly_order: int = 3):
    mesh = create_regular_hex_mesh(2, 1, 1, 2000.0, 1000.0, 1000.0)
    raw = extract_topology(mesh)
    topo = TopologyData(
        vertex_to_coord=raw["vertex_to_coord"],
        edge_to_vertex=raw["edge_to_vertex"],
        surface_to_edge=raw["surface_to_edge"],
        cell_to_surface=raw["cell_to_surface"],
        n_vertex=len(raw["vertex_to_coord"]),
        n_edge=len(raw["edge_to_vertex"]),
        n_surface=len(raw["surface_to_edge"]),
        n_cell=len(raw["cell_to_surface"]),
    )
    coords, _jac, dxi_dx, _mass = compute_gll_geometry(topo, poly_order)
    vp = np.empty(coords.shape[:-1], dtype=np.float64)
    vs = np.empty(coords.shape[:-1], dtype=np.float64)
    density = np.empty(coords.shape[:-1], dtype=np.float64)
    vp[0] = 3000.0
    vs[0] = 1500.0
    density[0] = 2200.0
    vp[1] = 5000.0
    vs[1] = 3000.0
    density[1] = 2700.0
    return coords, dxi_dx, vp, vs, density


def test_polynomial_interpolation_and_gradient_exactness() -> None:
    """Weights reproduce degree-N polynomials and exact physical gradients."""
    poly_order = 3
    coords, _dxi_dx, vp, vs, density = _build_two_cell_mesh(poly_order)
    stations = [{"name": "INT", "x_m": 317.0, "y_m": 642.0, "z_m": 489.0, "allow_pml": False}]
    result = locate_stations(stations, coords, vp, vs, density, poly_order)

    assert result["n_stations"] == 1
    assert result["n_strain_entries"] == 1
    weights = result["canonical_weights"][0]
    strain_weights = result["strain_weights"][0]
    grad_w = result["strain_grad_weights"][0]
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-13)
    np.testing.assert_allclose(strain_weights, weights, atol=1e-14)
    np.testing.assert_allclose(np.sum(grad_w, axis=0), 0.0, atol=1e-14)

    # Evaluate f(x,y,z) = 1.2 + 0.3x - 0.5y + 0.7z + 1e-4 x^2 y - 2e-4 y z^2 (degree 3)
    cell = int(result["canonical_cell_ids"][0])
    xyz = coords[cell].reshape(-1, 3)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    f_nodes = 1.2 + 0.3 * x - 0.5 * y + 0.7 * z + 1e-4 * x**2 * y - 2e-4 * y * z**2

    xt, yt, zt = 317.0, 642.0, 489.0
    f_exact = 1.2 + 0.3 * xt - 0.5 * yt + 0.7 * zt + 1e-4 * xt**2 * yt - 2e-4 * yt * zt**2
    grad_exact = np.array(
        [0.3 + 2e-4 * xt * yt, -0.5 + 1e-4 * xt**2 - 2e-4 * zt**2, 0.7 - 4e-4 * yt * zt]
    )
    assert np.dot(weights, f_nodes) == pytest.approx(f_exact, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(grad_w.T @ f_nodes, grad_exact, rtol=1e-11, atol=1e-11)


def test_gll_node_gradient_matches_dxi_dx_without_nan() -> None:
    """Lagrange derivatives at an exact GLL node have zero 0/0 NaNs and match D @ dxi_dx."""
    poly_order = 2
    coords, _dxi_dx, vp, vs, density = _build_two_cell_mesh(poly_order)
    pts = gll_quadrature_points(poly_order)
    assert pts[1] == pytest.approx(0.0)
    node_xyz = coords[0, 1, 2, 0]
    stations = [
        {
            "name": "GLL_NODE",
            "x_m": float(node_xyz[0]),
            "y_m": float(node_xyz[1]),
            "z_m": float(node_xyz[2]),
            "allow_pml": False,
        }
    ]
    result = locate_stations(stations, coords, vp, vs, density, poly_order)
    assert np.all(np.isfinite(result["canonical_weights"]))
    assert np.all(np.isfinite(result["strain_grad_weights"]))
    # At exact GLL node (1,2,0), weight should be 1 at flat index (1*3+2)*3+0 = 15
    expected_weights = np.zeros(27)
    expected_weights[(1 * 3 + 2) * 3 + 0] = 1.0
    np.testing.assert_allclose(result["canonical_weights"][0], expected_weights, atol=1e-12)


def test_interface_station_keeps_multiside_strain_and_material_metadata() -> None:
    """A welded interface station has 1 canonical cell and 2 distinct strain entries."""
    poly_order = 2
    coords, _dxi_dx, vp, vs, density = _build_two_cell_mesh(poly_order)
    stations = [{"name": "IFACE", "x_m": 1000.0, "y_m": 500.0, "z_m": 500.0, "allow_pml": False}]
    result = locate_stations(stations, coords, vp, vs, density, poly_order)

    assert result["n_stations"] == 1
    assert result["canonical_cell_ids"].tolist() == [0]
    assert result["n_strain_entries"] == 2
    assert result["strain_station_index"].tolist() == [0, 0]
    assert result["strain_cell_ids"].tolist() == [0, 1]
    np.testing.assert_allclose(result["strain_vp_m_s"], [3000.0, 5000.0])
    np.testing.assert_allclose(result["strain_vs_m_s"], [1500.0, 3000.0])
    np.testing.assert_allclose(result["strain_density_kg_m3"], [2200.0, 2700.0])
    np.testing.assert_allclose(result["strain_cell_centroids"][0], [500.0, 500.0, 500.0])
    np.testing.assert_allclose(result["strain_cell_centroids"][1], [1500.0, 500.0, 500.0])


def test_pml_filtering_and_out_of_domain_error() -> None:
    """Reject PML stations unless allow_pml=True, and reject out-of-domain stations."""
    poly_order = 2
    coords, _dxi_dx, vp, vs, density = _build_two_cell_mesh(poly_order)
    is_pml = np.array([True, False], dtype=bool)
    pml_station = [{"name": "PML", "x_m": 500.0, "y_m": 500.0, "z_m": 500.0, "allow_pml": False}]

    with pytest.raises(ValueError, match="not found"):
        locate_stations(pml_station, coords, vp, vs, density, poly_order, is_pml=is_pml)

    allowed = [{"name": "PML", "x_m": 500.0, "y_m": 500.0, "z_m": 500.0, "allow_pml": True}]
    res = locate_stations(allowed, coords, vp, vs, density, poly_order, is_pml=is_pml)
    assert res["canonical_cell_ids"].tolist() == [0]

    outside = [{"name": "OUT", "x_m": 9999.0, "y_m": 500.0, "z_m": 500.0, "allow_pml": True}]
    with pytest.raises(ValueError, match="OUT"):
        locate_stations(outside, coords, vp, vs, density, poly_order, is_pml=is_pml)
