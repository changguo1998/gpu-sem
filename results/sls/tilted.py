"""Reciprocal PyFK tensor for the tilted free surface."""

import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

from results.elastic.geometry import tilted
from results.elastic.packet import ROOT, pulse
from results.elastic.verify_geometry import score

from .geometry import Medium, run
from .scattering import relative


def johnson(analytical, times):
    # Remove square-root endpoint singularities in the slowness integral.
    def integrate(function, lower, upper, nodes, weights, args, count):
        phase = nodes * np.pi / 2
        return analytical.integrate_batched_general(
            function, lower, upper, np.sin(phase), weights * np.cos(phase) * np.pi / 2, args, 1
        )

    radius = np.linalg.norm(analytical.RECEIVER_B)
    head = 1250 / 4000 + 500 * np.sqrt(2300**-2 - 4000**-2)
    edges = np.unique(np.r_[np.linspace(0, 2, 101), radius / 4000, head, radius / 2300])
    nodes, weights = np.polynomial.legendre.leggauss(16)
    samples = (edges[:-1, None] + np.diff(edges)[:, None] * (nodes + 1) / 2).ravel()
    quadrature = (np.diff(edges)[:, None] * weights / 2).ravel()
    steps = analytical.reference.compute_step_response(
        4000,
        2300,
        2500,
        analytical.RECEIVER_B,
        analytical.SOURCE_A,
        samples,
        n_quad_pts=128,
        n_seg=1,
        integrate_segments=integrate,
    )
    # Integrate the step tensor against the derivative of the applied force.
    kernel = pulse(times[:, None] - samples - 0.75, 2)[1] * quadrature
    return (kernel @ steps.reshape(len(samples), 9)).reshape(-1, 3, 3).transpose(0, 2, 1)


def reference(root):
    root.mkdir(parents=True, exist_ok=True)
    analytical = import_module("examples.verification.surface-lamb.run")
    times = np.arange(1001) * 0.002
    medium = Medium(4000, 2300, 2500, 25, 35, 2)
    stress, shear, bulk, _, _, modulus, lame, _ = medium.sls_parameters()
    assert (
        analytical.earliest_boundary_reflection_s() * 4000 / np.sqrt((lame + 2 * modulus) / 2500)
        > 2
    )
    np.savez(
        root / "tensor.npz",
        time_s=times,
        source=[0, 0, 500],
        offsets=np.array([[1250, 0, 0]]),
        stf_t=times,
        stf_values=pulse(times - 0.75, 2)[0],
        tau_times=[stress, shear, bulk],
    )
    subprocess.run(
        [
            ROOT / "reference_solvers/.venv/bin/python",
            Path(__file__).with_name("surface_reference.py"),
            root,
            "tensor",
        ],
        check=True,
    )
    with np.load(root / "tensor-reference.npz") as data:
        fine = data["fine"]
        elastic = data["elastic"]
        coarse = data["base"]
    tensor = johnson(analytical, times)
    axes = np.stack([analytical.E_RADIAL, analytical.E_VERTICAL], axis=1)
    expected = axes.T @ tensor @ axes
    for index in np.ndindex(2, 2):
        selection = (slice(None), *index)
        errors = (
            relative(elastic[selection], expected[selection]),
            relative(coarse[selection], fine[selection]),
        )
        print("tensor", index, errors, flush=True)
        assert max(errors) <= 0.002
    return fine


def verify(root):
    analytical = import_module("examples.verification.surface-lamb.run")
    target = reference(root)
    for index, mode in enumerate(("radial", "normal")):
        for angle in (0, 15, 30):
            _, rotation = tilted(angle)
            record = run(root / f"{mode}-{angle}", "tilted", angle, mode)
            local = record["displacement"] @ rotation
            if not angle:
                baseline = local
            assert score(local, baseline, 0.001)
            projected = analytical.project_rtz(local[:, 0])
            assert score(projected[:, [0, 2]], target[:, :, index], 0.02, True)
            assert abs(projected[:, 1]).max() <= 0.001 * abs(target[:, :, index]).max()
            stress = record["stress"][:, record["strain_station_index"] > 0]
            tensor = stress[..., [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(*stress.shape[:2], 3, 3)
            for station in tensor.swapaxes(0, 1):
                assert np.linalg.norm(station @ rotation[:, 2]) <= 0.02 * np.linalg.norm(station)


if __name__ == "__main__":
    (reference if sys.argv[1] == "reference" else verify)(Path(sys.argv[2]))
