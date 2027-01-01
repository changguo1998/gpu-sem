"""Station-only CUDA packet inputs for a weld or a single absorbing face."""

import numpy as np

from preprocess.gll_geometry import gll_quadrature_points, gll_weights
from preprocess.pml_cpml import apply_cpml_mass_correction, compute_cpml_parameters
from preprocess.station_locator import locate_stations

from .packet_reference import SAMPLE, initial_profiles, interface, speed_limit
from .station_cases import ROOT


def geometry(case, spacing, expanded, thickness):
    # No wave starting anywhere in the compact incident support may return
    # from the left edge or the reference right edge in the measurement window.
    distance = max(speed_limit(case.left), speed_limit(case.right)) * case.duration
    radius = abs(case.positions).max()
    left = max((distance + 14 * case.width + radius) / 2, 14 * case.width) + 5000
    right = (distance + radius) / 2 + 5000 if expanded or case.branch else 0.0
    left_cells = int(np.ceil(left / spacing))
    right_cells = int(np.ceil(right / spacing)) + (
        0 if case.branch else round(thickness / spacing)
    )
    period = 2 * np.pi / case.tangent if case.angle else 2000.0
    sizes = np.array([spacing, period / 4, 500.0])
    return (left_cells + right_cells, 4, 1), sizes, left_cells * spacing


def grid(dimensions, sizes):
    local = np.indices((6, 6, 6))[:, None]
    elements = np.indices(dimensions).reshape(3, -1, 1, 1, 1)
    locations = (gll_quadrature_points(5) + 1) / 2
    coords = np.moveaxis(elements + locations[local], 0, -1) * sizes
    indices = elements * 5 + local
    for axis in (1, 2):
        indices[axis] %= dimensions[axis] * 5
    node_ids = np.ravel_multi_index(tuple(indices), (dimensions[0] * 5 + 1, 20, 5)).astype(
        np.int32
    )
    return coords, node_ids, elements[0].ravel()


def incident(case, coords, node_ids, origin):
    positions, inverse = np.unique(coords[..., 0].ravel() - origin, return_inverse=True)
    profile = initial_profiles(case, positions)
    phase = np.exp(1j * case.tangent * coords[..., 1].ravel())
    _, unique = np.unique(node_ids, return_index=True)
    for start in (0, 3, 6):
        yield (profile[inverse[unique], start : start + 3] * phase[unique, None]).real
    for group in (slice(9, 27), slice(27, None)):
        for start in range(0, len(phase), 50000):
            selected = slice(start, start + 50000)
            yield (profile[inverse[selected], group] * phase[selected, None]).real


def absorption(coords, lengths, thickness, velocity, solver_dt, mass):
    bounds = {
        f"{axis}{side}": value
        for axis, length in zip("xyz", lengths)
        for side, value in (("min", 0.0), ("max", length))
    }
    widths = dict.fromkeys(bounds, 0.0)
    widths["xmax"] = thickness
    active = coords[..., 0].mean(axis=(1, 2, 3)) > lengths[0] - thickness
    parameters = compute_cpml_parameters(coords, active, bounds, widths, velocity, 1.0, solver_dt)
    np.testing.assert_array_equal(parameters["pml_region"], active.astype(int))
    corrected = apply_cpml_mass_correction(
        mass, parameters["pml_K"], parameters["pml_d"], parameters["pml_region"], solver_dt
    )
    return corrected, dict(parameters, is_pml=active.astype(np.int8))


def simulate(
    case, archive, *, expanded=False, spacing=500.0, solver_dt=0.002, thickness=2500.0, steps=None
):
    # Construct the same incident field and periodic connectivity on both domains.
    dimensions, sizes, origin = geometry(case, spacing, expanded, thickness)
    lengths = sizes * dimensions
    coords, node_ids, planes = grid(dimensions, sizes)
    shape = node_ids.shape
    print(
        case.label,
        "grid",
        dimensions,
        "steps",
        steps or round(case.duration / solver_dt),
        flush=True,
    )
    minimum = sizes.min() * (1 + gll_quadrature_points(5)[1]) / 2
    assert solver_dt * max(speed_limit(case.left), speed_limit(case.right)) / minimum < 0.5
    side = (planes * spacing >= origin).astype(int)
    materials = (case.left, case.right)

    def field(name):
        values = np.array([getattr(material, name) for material in materials])
        return np.broadcast_to(values[side, None, None, None], shape)

    # Element-local material and memory parameters preserve both sides at the weld.
    parameters = [material.sls_parameters() for material in materials]

    def parameter(index):
        return np.array([values[index] for values in parameters])[side]

    times = [
        np.broadcast_to(parameter(index)[:, None, None, None], shape + (3,)) for index in range(3)
    ]
    density, primary, shear = map(field, ("density_kg_m3", "vp_ref_m_s", "vs_ref_m_s"))
    jacobian = sizes.prod() / 8
    weights = gll_weights(gll_quadrature_points(5), 5)
    mass = density * jacobian * np.einsum("i,j,k->ijk", weights, weights, weights)
    cpml = None
    if not case.branch:
        mass, cpml = absorption(coords, lengths, thickness, primary, solver_dt, mass)
    specs = [
        dict(name=f"R{index}", x_m=origin + position, y_m=sizes[1] / 2, z_m=sizes[2] / 2)
        for index, position in enumerate(case.positions)
    ]
    locations = locate_stations(specs, coords, primary, shear, density, 5)
    output = interface.propagate(
        ROOT / "bin/sem_interface_cuda",
        "p4",
        5,
        dimensions,
        lengths,
        solver_dt,
        steps or round(case.duration / solver_dt),
        round(SAMPLE / solver_dt),
        locations,
        coords,
        node_ids,
        mass,
        jacobian,
        np.diag(2 / sizes),
        density,
        primary,
        shear,
        parameter(5),
        parameter(6),
        times,
        incident(case, coords, node_ids, origin),
        stations_only=True,
        archive=archive,
        cpml_fields=cpml,
        pml_xmax=0 if case.branch else round(thickness / spacing),
    )[-1]
    np.testing.assert_allclose(output["coords"][:, 0] - origin, case.positions, atol=1e-8)
    times_expected = (
        case.samples if steps is None else case.samples[: round(steps * solver_dt / SAMPLE)]
    )
    np.testing.assert_allclose(output["time_s"], times_expected, rtol=1e-6)
    return traces(output, case)


def traces(output, case):
    """Columns match the continuous packet state. Preserve separate welded tractions."""
    rows = []
    for index, position in enumerate(case.positions):
        entries = np.flatnonzero(output["strain_station_index"] == index)
        centroids = output["strain_cell_centroid"][entries, 0]
        if case.branch and position == 0:
            assert len(entries) == 2
            rows.extend([[entry] for entry in entries[np.argsort(centroids)]])
        else:
            rows.append(entries)

    def sample(name):
        return np.stack([output[name][:, indices].mean(axis=1) for indices in rows], axis=1)

    motion = output["displacement"]
    if case.branch:
        motion = np.insert(motion, 0, motion[:, 0], axis=1)
    result = np.concatenate(
        (
            motion,
            sample("stress")[:, :, [0, 3, 4]],
            sample("divergence").reshape(*motion.shape[:2], 1),
            sample("rotation")[:, :, 2:3],
        ),
        axis=2,
    )
    valid = np.isfinite(result).all(axis=(1, 2))
    for field in (
        "displacement",
        "velocity",
        "acceleration",
        "stress",
        "strain",
        "rotation",
        "divergence",
        "pressure",
    ):
        valid &= np.isfinite(output[field]).reshape(len(valid), -1).all(axis=1)
    invalid = np.flatnonzero(~valid)
    if invalid.size:
        raise FloatingPointError(f"nonfinite packet at {output['time_s'][invalid[0]]:.6g} s")
    return result
