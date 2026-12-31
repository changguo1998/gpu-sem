"""Measure complex surface wavenumbers from propagating SLS packets."""

import argparse

import numpy as np

if __package__:
    from .run import ViscoelasticMedium, _resolve_solver, propagate
else:
    from run import ViscoelasticMedium, _resolve_solver, propagate
from scipy.optimize import brentq, root

from preprocess.gll_geometry import gll_quadrature_points, gll_weights
from preprocess.station_locator import locate_stations

UPPER = ViscoelasticMedium(3000, 1500, 2000, 25, 35)
LOWER = ViscoelasticMedium(5000, 3000, 2500, 60, 100)
THICKNESS = 1000.0
CENTER_M = 16000.0
OFFSETS = np.arange(11000.0, 13401.0, 300.0)
FREQUENCIES = np.linspace(0.5, 1.5, 101)
WEIGHTS = np.exp(-0.5 * ((FREQUENCIES - 1.0) / 0.1) ** 2)
WEIGHTS /= WEIGHTS.sum()


def dispersion(mode, frequency):
    """Outgoing exp(i k x - i omega t), decaying with depth."""
    omega = 2 * np.pi * frequency
    shear, lame, _ = UPPER.complex_moduli(omega)
    shear_squared = omega**2 * UPPER.density_kg_m3 / shear
    if mode == "Rayleigh":
        compressional_squared = omega**2 * UPPER.density_kg_m3 / (lame + 2 * shear)

        def residual(horizontal):
            normal_p = np.sqrt(horizontal**2 - compressional_squared)
            normal_s = np.sqrt(horizontal**2 - shear_squared)
            return (
                (2 * horizontal**2 - shear_squared) ** 2 - 4 * horizontal**2 * normal_p * normal_s
            ) / shear_squared**2

        estimate = np.sqrt(shear_squared) / 0.93
    else:
        substrate = LOWER.complex_moduli(omega)[0]
        substrate_squared = omega**2 * LOWER.density_kg_m3 / substrate

        def residual(horizontal):
            vertical = np.sqrt(shear_squared - horizontal**2)
            decay = np.sqrt(horizontal**2 - substrate_squared)
            return THICKNESS * (
                vertical * np.sin(vertical * THICKNESS)
                - substrate / shear * decay * np.cos(vertical * THICKNESS)
            )

        # Bracket the elastic fundamental before continuing into complex wavenumbers.
        cutoff = THICKNESS * np.sqrt((shear_squared - substrate_squared).real)
        vertical_phase = brentq(
            lambda phase: (
                phase * np.tan(phase) - (substrate / shear).real * np.sqrt(cutoff**2 - phase**2)
            ),
            0.0,
            min(cutoff, np.pi / 2),
        )
        estimate = np.sqrt(shear_squared - (vertical_phase / THICKNESS) ** 2)

    def equations(parts):
        value = residual(complex(*parts))
        return value.real, value.imag

    solution = root(equations, [estimate.real, estimate.imag], tol=1e-12)
    horizontal = complex(*solution.x)
    if not (horizontal.real > 0 and horizontal.imag > 0 and abs(residual(horizontal)) < 1e-10):
        raise ValueError("Invalid complex dispersion root")
    if mode == "Rayleigh":
        return (
            horizontal,
            np.sqrt(horizontal**2 - compressional_squared),
            np.sqrt(horizontal**2 - shear_squared),
        )
    vertical = np.sqrt(shear_squared - horizontal**2)
    if not 0 < vertical.real * THICKNESS < np.pi / 2:
        raise ValueError("Expected fundamental Love mode")
    return horizontal, vertical, np.sqrt(horizontal**2 - substrate_squared)


def depth_profile(mode, horizontal, first, second, depth, upper):
    # Normalize vertical (Rayleigh) or transverse (Love) surface displacement to one.
    profile = np.zeros((len(depth), 3), dtype=complex)
    derivative = np.zeros_like(profile)
    if mode == "Love":
        profile[upper, 1] = np.cos(first * depth[upper])
        derivative[upper, 1] = -first * np.sin(first * depth[upper])
        profile[~upper, 1] = np.cos(first * THICKNESS) * np.exp(
            -second * (depth[~upper] - THICKNESS)
        )
        derivative[~upper, 1] = -second * profile[~upper, 1]
    else:
        potential = -2j * horizontal * first / (second**2 + horizontal**2)
        normalizer = -first + 1j * horizontal * potential
        primary = np.exp(-first * depth) / normalizer
        secondary = potential * np.exp(-second * depth) / normalizer
        profile[:, 0] = 1j * horizontal * primary + second * secondary
        profile[:, 2] = -first * primary + 1j * horizontal * secondary
        derivative[:, 0] = -1j * horizontal * first * primary - second**2 * secondary
        derivative[:, 2] = first**2 * primary - 1j * horizontal * second * secondary
    return profile, derivative


def initial_packet(mode, roots, horizontal_positions, depth, upper, layers=None):
    # Evaluate the separable Fourier sum on the x-z section before expanding along y.
    horizontal = roots[:, 0] if layers is None else roots[0]
    omega = 2 * np.pi * FREQUENCIES
    phases = np.exp(1j * np.outer(horizontal_positions, horizontal)) * WEIGHTS

    def synthesize(values):
        return (phases @ values.reshape(len(omega), -1)).real.reshape(
            len(phases), *values.shape[1:]
        )

    profiles, derivatives = (
        roots[1:]
        if layers is not None
        else map(
            np.asarray,
            zip(*[depth_profile(mode, *parameters, depth, upper) for parameters in roots]),
        )
    )
    motion = [synthesize(profiles * (-1j * omega[:, None, None]) ** power) for power in range(3)]
    gradient = 1j * horizontal[:, None, None] * profiles
    trace = gradient[:, :, 0] + derivatives[:, :, 2]
    strain = np.stack(
        [
            gradient[:, :, 0] - trace / 3,
            -trace / 3,
            trace,
            gradient[:, :, 1] / 2,
            (gradient[:, :, 2] + derivatives[:, :, 0]) / 2,
            derivatives[:, :, 1] / 2,
        ],
        axis=-1,
    )
    memory = np.empty((len(phases), len(depth), 3, 6))
    materials = (
        ((upper, UPPER), (~upper, LOWER))
        if layers is None
        else [(upper == index, medium) for index, medium in enumerate(layers)]
    )
    for mask, medium in materials:
        if not mask.any():
            continue
        relaxation, _, _, shear_weights, bulk_weights, shear, _, bulk = medium.sls_parameters()
        for mechanism in range(3):
            factors = np.full(6, 2 * shear * shear_weights[mechanism])
            factors[2] = bulk * bulk_weights[mechanism]
            memory[:, mask, mechanism] = synthesize(
                strain[:, mask] * factors / (1 - 1j * omega[:, None, None] * relaxation[mechanism])
            )
    return motion, memory, synthesize(strain)


def simulate(mode, roots, solver_path, *, layers=None, solver_dt=0.002, steps=None, archive=None):
    center = CENTER_M if layers is None else 20000.0
    order = 5
    points = gll_quadrature_points(order)
    weights = gll_weights(points, order)
    spacing = 500.0
    dimensions = (104, 1, 20) if layers is None else (128, 1, 32)
    cell_x, cell_y, cell_z = np.indices(dimensions).reshape(3, -1)
    cell_count = len(cell_x)
    shape = (cell_count,) + (order + 1,) * 3
    local_x, local_y, local_z = np.indices(shape[1:])
    coords = np.empty(shape + (3,))
    indices = []
    for axis, (cells, local) in enumerate(
        ((cell_x, local_x), (cell_y, local_y), (cell_z, local_z))
    ):
        coords[..., axis] = spacing * (cells[:, None, None, None] + (points[local] + 1) / 2)
        indices.append(cells[:, None, None, None] * order + local)
    # Periodic across the propagation plane, free surface at z=0.
    node_ids = np.ravel_multi_index(
        (indices[0], indices[1] % order, indices[2]),
        (dimensions[0] * order + 1, order, dimensions[2] * order + 1),
    ).astype(np.int32)
    if layers is None:
        materials = (UPPER, LOWER)
        layer_ids = ((cell_z * spacing >= THICKNESS) & (mode != "Rayleigh")).astype(int)
    else:
        materials = layers
        layer_ids = np.minimum(cell_z // 3, 2)

    def material(name):
        values = np.array([getattr(item, name) for item in materials], float)
        return np.broadcast_to(values[layer_ids, None, None, None], shape)

    density = material("density_kg_m3")
    velocity_p = material("vp_ref_m_s")
    velocity_s = material("vs_ref_m_s")
    params = [item.sls_parameters() for item in materials]

    def parameter(index):
        return np.array([item[index] for item in params])[layer_ids]

    relaxation_times = [
        np.broadcast_to(parameter(i)[:, None, None, None, :], shape + (3,)) for i in range(3)
    ]
    jacobian = (spacing / 2) ** 3
    mass = density * jacobian * np.einsum("i,j,k->ijk", weights, weights, weights)
    stations = [
        dict(name=f"S{i}", x_m=center + distance, y_m=spacing / 2, z_m=0.0)
        for i, distance in enumerate(OFFSETS)
    ]
    if layers is not None:
        stations.extend(
            dict(name=f"D{i}", x_m=center + OFFSETS[4], y_m=spacing / 2, z_m=i * spacing)
            for i in range(1, 9)
        )
    locations = locate_stations(stations, coords, velocity_p, velocity_s, density, order)

    # Keep separate strain and memory values on the two sides of the Love interface.
    positions, horizontal_index = np.unique(coords[..., 0].ravel(), return_inverse=True)
    depth_index = (cell_z[:, None, None, None] * (order + 1) + local_z).ravel()
    depths = (spacing * (np.arange(dimensions[2])[:, None] + (points + 1) / 2)).ravel()
    upper = (np.repeat(np.arange(dimensions[2]), order + 1) * spacing < THICKNESS) | (
        mode == "Rayleigh"
    )
    if layers is not None:
        upper = np.minimum(np.arange(len(depths)) // 18, 2)
    motion, memory, strain = initial_packet(mode, roots, positions - center, depths, upper, layers)
    _, unique = np.unique(node_ids.ravel(), return_index=True)
    initial = [field[horizontal_index[unique], depth_index[unique]] for field in motion]
    initial.extend([memory[horizontal_index, depth_index], strain[horizontal_index, depth_index]])
    return propagate(
        solver_path,
        mode,
        order,
        dimensions,
        np.multiply(dimensions, spacing),
        solver_dt,
        steps or round(20 / solver_dt),
        round(0.01 / solver_dt),
        locations,
        coords,
        node_ids,
        mass,
        jacobian,
        np.eye(3) * 2 / spacing,
        density,
        velocity_p,
        velocity_s,
        parameter(5),
        parameter(6),
        relaxation_times,
        initial,
        stations_only=True,
        archive=archive,
    )[-1]


def check_mode(mode, solver_path):
    roots = np.array([dispersion(mode, frequency) for frequency in FREQUENCIES])
    stations = simulate(mode, roots, solver_path)
    times = stations["time_s"]
    np.testing.assert_allclose(times, np.arange(1, 2001) * 0.01, rtol=1e-6)
    np.testing.assert_allclose(stations["coords"][:, 0], CENTER_M + OFFSETS)
    measured = stations["displacement"][:, :, 2 if mode == "Rayleigh" else 1]
    expected = (
        np.exp(-2j * np.pi * np.outer(times, FREQUENCIES))
        @ (WEIGHTS[:, None] * np.exp(1j * np.outer(roots[:, 0], OFFSETS)))
    ).real
    error = np.linalg.norm(measured - expected, axis=0) / np.linalg.norm(expected, axis=0)
    print(f"{mode} max station L2={error.max():.6g}")
    passed = bool(error.max() <= 0.02)
    for frequency in (0.9, 1.0, 1.1):
        omega = 2 * np.pi * frequency
        horizontal = dispersion(mode, frequency)[0]

        def measure(records):
            spectrum = np.exp(1j * omega * times) @ records
            phase_gradient = np.polyfit(OFFSETS, np.unwrap(np.angle(spectrum)), 1)[0]
            attenuation = -np.polyfit(OFFSETS, np.log(abs(spectrum)), 1)[0]
            return np.array([omega / phase_gradient, attenuation])

        target = np.array([omega / horizontal.real, horizontal.imag])
        observed = measure(measured)
        relative = np.abs(observed / target - 1)
        window = np.abs(measure(expected) / target - 1)
        passed &= bool(np.all(relative <= [0.005, 0.05]) and np.all(window <= [0.0005, 0.005]))
        print(
            f"{mode} {frequency:g} Hz target={target} measured={observed} relative={relative} window={window}"
        )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "cuda", "auto"], default="auto")
    _, solver_path = _resolve_solver(parser.parse_args().backend)
    results = [check_mode(mode, solver_path) for mode in ("Rayleigh", "Love")]
    print("VERDICT:", "PASS" if all(results) else "FAIL")
    raise SystemExit(int(not all(results)))
