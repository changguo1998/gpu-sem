"""Conforming eight-node meshes for the elastic geometry benchmarks."""

import meshio
import numpy as np
from scipy.spatial.transform import Rotation

from examples._shared.mesh_gen import create_rectilinear_hex_mesh


def tilted(angle):
    axis = np.array([1.0, 2.0, 0.0]) / np.sqrt(5)
    rotation = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
    horizontal = np.arange(-24, 25) * 250.0
    mesh = create_rectilinear_hex_mesh(horizontal, horizontal, np.arange(25) * 250.0)
    mesh.points[:] = mesh.points @ rotation.T
    return mesh, rotation


def block(points):
    """Index a structured block in positive Gmsh order."""
    indices = np.arange(np.prod(points.shape[:-1])).reshape(points.shape[:-1])
    cells = np.stack(
        [
            indices[
                i : i + indices.shape[0] - 1,
                j : j + indices.shape[1] - 1,
                k : k + indices.shape[2] - 1,
            ]
            for i, j, k in (
                (0, 0, 0),
                (1, 0, 0),
                (1, 1, 0),
                (0, 1, 0),
                (0, 0, 1),
                (1, 0, 1),
                (1, 1, 1),
                (0, 1, 1),
            )
        ],
        axis=-1,
    ).reshape(-1, 8)
    return points.reshape(-1, 3), cells


def join(blocks):
    points = []
    cells = []
    offset = 0
    for vertices, connectivity in blocks:
        points.append(vertices)
        cells.append(connectivity + offset)
        offset += len(vertices)
    points, indices = np.unique(np.round(np.concatenate(points), 9), axis=0, return_inverse=True)
    return meshio.Mesh(points, [("hexahedron", indices.ravel()[np.concatenate(cells)])])


def edges(limit, inner, count):
    outer = np.arange(inner + 500, limit + 1, 500)
    return np.r_[-outer[::-1], np.linspace(-inner, inner, count + 1), outer]


def sphere(count):
    grid = edges(13000, 1500, count)
    vertices, cells = block(np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1))
    outside = np.max(np.abs(vertices[cells].mean(axis=1)), axis=1) > 1500
    blocks = [(vertices, cells[outside])]
    axis = np.linspace(-1, 1, count + 1)
    blocks.append(block(400 * np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)))
    inside = len(blocks[0][1])
    first, second = np.meshgrid(axis, axis, indexing="ij")
    layers = np.linspace(0, 1, count // 4 + 1)[None, None, :, None]
    # Each face has an outward third axis and right-handed tangents.
    for inner in (True, False):
        for direction in range(3):
            for sign in (-1, 1):
                face = np.roll(
                    np.stack([sign * first, second, sign * np.ones_like(first)], axis=-1),
                    direction,
                    axis=-1,
                )[:, :, None, :]
                surface = 1000 * face / np.linalg.norm(face, axis=-1, keepdims=True)
                start, end = (400 * face, surface) if inner else (surface, 1500 * face)
                blocks.append(block(start + (end - start) * layers))
    mesh = join(blocks)
    mask = np.zeros(len(mesh.cells[0].data), bool)
    mask[inside : inside + count**3 + 6 * count**2 * (count // 4)] = True
    return mesh, mask


def canyon(count, flat):
    horizontal = edges(24000, 2000, 2 * count)
    depth = horizontal[len(horizontal) // 2 :]
    axial = np.array([0.0, 250.0])
    vertices, cells = block(
        np.stack(np.meshgrid(horizontal, axial, depth, indexing="ij"), axis=-1)
    )
    if flat:
        return join([(vertices, cells)])
    outside = np.max(np.abs(vertices[cells].mean(axis=1)[:, [0, 2]]), axis=1) > 2000
    angles = np.linspace(0, np.pi, 4 * count + 1)
    arc = 1000 * np.stack([np.cos(angles), np.zeros_like(angles), np.sin(angles)], axis=-1)
    line = np.linspace(0, 2000, count + 1)
    outer = np.stack(
        [
            np.r_[
                np.full(count, 2000),
                np.linspace(2000, -2000, 2 * count + 1),
                np.full(count, -2000),
            ],
            np.zeros_like(angles),
            np.r_[line[:-1], np.full(2 * count + 1, 2000), line[:-1][::-1]],
        ],
        axis=-1,
    )
    layers = np.linspace(0, 1, count + 1)[:, None, None, None]
    shell = arc + layers * (outer - arc) + axial[None, :, None, None] * np.array([0, 1, 0])
    return join([(vertices, cells[outside]), block(shell)])


def receivers(kind):
    if kind == "canyon":
        angle = np.deg2rad(np.arange(30, 151, 30))
        return np.array(
            [[1000 * np.cos(value), 125, 1000 * np.sin(value)] for value in angle]
            + [[offset, 125, 0] for offset in (-2000, -1500, 1500, 2000)]
        )
    return np.array(
        [
            radius
            * np.array(
                [np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)]
            )
            for radius, angles, bearings in [
                (2000, [20, 50, 80, 110, 140, 160], [15, 60, 90]),
                (600, [30, 90, 150], [15, 60]),
            ]
            for polar in np.deg2rad(angles)
            for azimuth in np.deg2rad(bearings)
        ]
    )
