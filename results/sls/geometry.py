"""Station-only three-mechanism geometry experiments."""

import sys
from functools import partial
from importlib import import_module
from pathlib import Path

import h5py
import numpy as np

from examples._shared.sls_reference import modulus
from preprocess.attenuation import write_attenuation_to_model
from results.elastic.packet import initial, pulse, solve
from results.elastic.preflight import main as pilot

Medium = import_module("examples.verification.visco-interface.run").ViscoelasticMedium
CANYON = Medium(4000, 2500, 2500, 25, 35)
BALL = Medium(3000, 1800, 2200, 25, 35)


def speeds(medium, frequency):
    stress, shear, bulk = medium.sls_parameters()[:3]
    shear_squared = modulus(-frequency, stress, shear, medium.vs_ref_m_s**2)
    bulk_squared = modulus(
        -frequency, stress, bulk, medium.vp_ref_m_s**2 - 4 * medium.vs_ref_m_s**2 / 3
    )
    return np.sqrt(bulk_squared + 4 * shear_squared / 3), np.sqrt(shear_squared)


def spectrum(period, cutoff):
    frequency = np.arange(1, period * cutoff + 1) / period
    return frequency, 4e-6 / np.sqrt(np.pi) / period * frequency**2 * np.exp(-(frequency**2))


def canyon_initial(points, mode, indices):
    frequency, weights = spectrum(64, 5)
    omega = 2 * np.pi * frequency
    wave = omega / speeds(CANYON, frequency)[1]
    angle = np.deg2rad(mode)
    stress, _, _, forcing, _, shear, *_ = CANYON.sls_parameters()
    motion = np.zeros((3, len(points), 3))
    strain = np.zeros((len(points), 6))
    memory = np.zeros((len(points), 3, 6))
    for sign in (-1, 1):
        direction = np.array([np.sin(angle), 0, sign * np.cos(angle)])
        distances, inverse = np.unique(np.round(points @ direction, 8), return_inverse=True)
        gradient = 0.5j * wave
        factors = np.column_stack(
            [
                np.ones_like(omega),
                -1j * omega,
                -(omega**2),
                gradient,
                gradient[:, None] * 2 * shear * forcing / (1 - 1j * omega[:, None] * stress),
            ]
        )
        for start in range(0, len(distances), 4096):
            stop = start + 4096
            mask = (inverse >= start) & (inverse < stop)
            phase = np.exp(1j * (distances[start:stop, None] * wave + 2 * omega))
            values = ((phase * weights) @ factors).real[inverse[mask] - start]
            motion[:, mask, 1] += values[:, :3].T
            for axis, component in ((0, 3), (2, 5)):
                strain[mask, component] += values[:, 3] * direction[axis]
                memory[mask, :, component] += values[:, 4:] * direction[axis]
    yield from motion
    yield memory[indices]
    yield strain[indices]


def material(path, kind, mode, points, lossless=False):
    with h5py.File(path) as data:
        cells = data["field/cell"]
        active = cells["vp"][:] == (3000 if kind == "sphere" else 4000)
        indices = cells["local_cell2rank_node"][:].ravel()
    if lossless:
        active.fill(False)
    write_attenuation_to_model(
        path,
        np.where(active, 35.0, np.inf),
        np.where(active, 25.0, np.inf),
        5,
        f0=2 if kind == "tilted" else 1,
    )

    def fields():
        if kind == "canyon":
            yield from canyon_initial(points, mode, indices)
            return
        yield from initial(kind, mode, points)
        # The incident pulse is still outside the lossy sphere.
        for start in range(0, len(indices), 100000):
            yield np.zeros((len(indices[start : start + 100000]), 18))
        speed = 4000 if mode == "P" else 2500
        derivative = -pulse(-(points[:, 2] + 7000) / speed)[1] / speed * 1e-6
        for start in range(0, len(indices), 100000):
            gradient = derivative[indices[start : start + 100000]]
            strain = np.zeros((len(gradient), 6))
            if mode == "P":
                strain[:, :2] = -gradient[:, None] / 3
                strain[:, 2] = gradient
            else:
                strain[:, 4] = gradient / 2
            yield strain

    return fields


run = partial(solve, material=material)
if __name__ == "__main__":
    pilot(Path(sys.argv[1]), run)
