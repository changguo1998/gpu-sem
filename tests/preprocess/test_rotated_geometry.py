import subprocess
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from examples._shared.mesh_gen import create_regular_hex_mesh
from preprocess.gll_geometry import compute_gll_geometry
from preprocess.partition import compute_global_cell2global_node
from preprocess.source_locator import HEX_REF_CORNERS_LOC, _newton_find_xi
from preprocess.topology_reader import TopologyData
from tools.gmsh_to_hdf5 import extract_topology, write_topology


def topology_data(mesh):
    fields = extract_topology(mesh)
    return TopologyData(
        **fields,
        n_vertex=len(mesh.points),
        n_cell=len(fields["cell_to_surface"]),
        n_surface=len(fields["surface_to_edge"]),
        n_edge=len(fields["edge_to_vertex"]),
    )


def test_rotation_inverse():
    rotation = Rotation.from_euler("y", 45, degrees=True).as_matrix()
    point = np.array([0.21, -0.47, 0.53])
    result = _newton_find_xi(rotation @ point, HEX_REF_CORNERS_LOC @ rotation.T)
    assert result is not None
    np.testing.assert_allclose(result, point, atol=1e-12)


def test_rotation_metric(tmp_path):
    mesh = create_regular_hex_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    mesh.points[:] = Rotation.from_euler("y", 30, degrees=True).apply(mesh.points)
    model = tmp_path / "model.h5"
    write_topology(model, extract_topology(mesh))
    subprocess.run(
        [
            Path("bin/sem_preprocess").absolute(),
            "stage1",
            model,
            "--N",
            "4",
            "--cfl-safety",
            "0.4",
        ],
        check=True,
    )
    with h5py.File(model) as data:
        actual = data["field/element/dxi_dx"][:]
    np.testing.assert_allclose(
        actual, compute_gll_geometry(topology_data(mesh), 4)[2], atol=1e-12, rtol=1e-12
    )


def test_face_pairing():
    for rotation in Rotation.create_group("O"):
        mesh = create_regular_hex_mesh(2, 1, 1, 2.0, 1.0, 1.0)
        cells = mesh.cells[0].data
        corners = mesh.points[cells[1]]
        rotated = rotation.apply(corners - corners.mean(axis=0)) + corners.mean(axis=0)
        cells[1] = cells[1, np.linalg.norm(rotated[:, None] - corners, axis=-1).argmin(axis=1)]
        topology = topology_data(mesh)
        coords, jacobian, *_ = compute_gll_geometry(topology, 4)
        assert jacobian.min() > 0
        ids, count = compute_global_cell2global_node(topology, 5)
        assert count == 225
        _, left, right = np.intersect1d(*ids, return_indices=True)
        np.testing.assert_allclose(
            coords[0].reshape(-1, 3)[left], coords[1].reshape(-1, 3)[right], atol=1e-12
        )


def test_cpp_shared_faces(tmp_path):
    mesh = create_regular_hex_mesh(2, 2, 2, 2000.0, 2000.0, 2000.0)
    cells = mesh.cells[0].data
    for cell, rotation in zip(cells, Rotation.create_group("O")):
        corners = mesh.points[cell]
        center = corners.mean(axis=0)
        rotated = rotation.apply(corners - center) + center
        cell[:] = cell[np.linalg.norm(rotated[:, None] - corners, axis=-1).argmin(axis=1)]
    model = tmp_path / "model.h5"
    write_topology(model, extract_topology(mesh))
    with h5py.File(model, "a") as data:
        for name, value in [("vp", 4000.0), ("vs", 2500.0), ("density", 2500.0)]:
            data.create_dataset(
                "field/element/" + name, data=np.full((8, 5, 5, 5), value), compression=None
            )
    subprocess.run(
        [
            Path("bin/sem_preprocess").absolute(),
            "run",
            model,
            "--N",
            "4",
            "--cfl-safety",
            "0.4",
            "--nx",
            "2",
            "--ny",
            "2",
            "--n-ranks",
            "1",
        ],
        cwd=tmp_path,
        check=True,
    )
    with h5py.File(model) as data:
        ids = data["partition/global_cell2global_node"][:]
        coords = data["field/element/coords"][:]
    python_ids, count = compute_global_cell2global_node(topology_data(mesh), 5)
    assert count == 729
    for mapping in (ids, python_ids):
        assert len(np.unique(mapping)) == count
        points = np.empty((count, 3))
        points[mapping] = coords
        np.testing.assert_allclose(points[mapping], coords, atol=1e-10)


def test_sheared_linear_field():
    mesh = create_regular_hex_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    mesh.points[:, 0] += 0.3 * mesh.points[:, 1]
    coords, jacobian, inverse, _ = compute_gll_geometry(topology_data(mesh), 4)
    assert np.all(jacobian > 0)
    gradient = np.array([2.0, -3.0, 4.0])
    reference_gradient = np.array([1.0, -1.2, 2.0])
    actual = inverse.reshape(-1, 3, 3) @ reference_gradient
    assert np.max(abs(actual - gradient)) < 1e-11
    natural = np.array([0.19, 0.21, -0.45])
    corners = mesh.points[mesh.cells[0].data[0]]
    target = (natural + 1) / 2
    target[0] += 0.3 * target[1]
    np.testing.assert_allclose(_newton_find_xi(target, corners), natural, atol=1e-10, rtol=0)
