"""Two finite layers over a half-space, exp(i*k*x-i*omega*t)."""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.optimize import root

from .geometry import Medium

surface = import_module("examples.verification.visco-interface.surface")
LAYERS = (
    Medium(3000, 1500, 2000, 25, 35),
    Medium(4000, 2100, 2300, 40, 60),
    Medium(5000, 3000, 2500, 60, 100),
)
FREQUENCIES = surface.FREQUENCIES
WEIGHTS = surface.WEIGHTS


def branch(mode, index):
    love = mode == "Love"
    size = 1 if love else 2
    previous = None
    speed = ((1.6408, 2.6661) if love else (1.5467, 2.4667))[index]
    results = []
    depths = np.repeat(np.arange(32), 6) * 0.5 + np.tile(
        (surface.gll_quadrature_points(5) + 1) * 0.25, 32
    )
    for frequency in FREQUENCIES:
        omega = 2 * np.pi * frequency
        # Use km and GPa to balance displacement and traction.
        for loss in [0, 0.5, 1] if previous is None else [1]:
            properties = []
            for medium in LAYERS:
                shear, lame, _ = medium.complex_moduli(omega)
                density = medium.density_kg_m3 / 1000
                elastic = density * (medium.vs_ref_m_s / 1000) ** 2
                longitudinal = density * (medium.vp_ref_m_s / 1000) ** 2
                properties.append(
                    (
                        density,
                        elastic + loss * (shear / 1e9 - elastic),
                        longitudinal + loss * ((lame + 2 * shear) / 1e9 - longitudinal),
                    )
                )

            def system(parts, profile=False):
                horizontal = omega / complex(*parts)
                columns = []
                for layer, (density, shear, longitudinal) in enumerate(properties):
                    decay = np.sqrt(horizontal**2 - omega**2 * density / shear)
                    primary = np.sqrt(horizontal**2 - omega**2 * density / longitudinal)
                    waves = []
                    for sign in (-1, 1) if layer < 2 else (-1,):
                        offset = 1.5 if sign == 1 else 0
                        if love:
                            waves.append((sign * decay, offset, [1, sign * decay * shear]))
                        else:
                            normal = shear * (horizontal**2 + decay**2)
                            waves.extend(
                                [
                                    (
                                        sign * primary,
                                        offset,
                                        [
                                            horizontal,
                                            sign * primary,
                                            2 * horizontal * sign * primary * shear,
                                            normal,
                                        ],
                                    ),
                                    (
                                        sign * decay,
                                        offset,
                                        [
                                            -sign * decay,
                                            -horizontal,
                                            -normal,
                                            -2 * horizontal * sign * decay * shear,
                                        ],
                                    ),
                                ]
                            )
                    for exponent, offset, state in waves:
                        state = np.array(state, complex)
                        column = np.zeros(5 * size, complex)
                        top = state * np.exp(-exponent * offset)
                        if layer == 0:
                            column[:size] = top[size:]
                        else:
                            column[(2 * layer - 1) * size : (2 * layer + 1) * size] = -top
                        if layer < 2:
                            column[(2 * layer + 1) * size : (2 * layer + 3) * size] = (
                                state * np.exp(exponent * (1.5 - offset))
                            )
                        columns.append((column, layer, exponent, offset, state))
                matrix = np.stack([item[0] for item in columns], axis=1)
                scale = np.linalg.norm(matrix, axis=0)
                normalized = matrix / scale
                if not profile:
                    determinant = np.linalg.det(normalized)
                    return determinant.real, determinant.imag
                _, singular, vectors = np.linalg.svd(normalized)
                assert singular[-1] < 1e-8
                values = np.zeros((len(depths), 3), complex)
                derivative = np.zeros_like(values)
                for coefficient, (_, layer, exponent, offset, state) in zip(
                    vectors[-1].conj() / scale, columns, strict=True
                ):
                    mask = np.minimum(np.arange(len(depths)) // 18, 2) == layer
                    amplitude = coefficient * np.exp(
                        exponent * (depths[mask] - 1.5 * layer - offset)
                    )
                    polarization = [0, state[0], 0] if love else [1j * state[0], 0, state[1]]
                    contribution = amplitude[:, None] * polarization
                    values[mask] += contribution
                    derivative[mask] += contribution * exponent / 1000
                normalization = values[0, 1 if love else 2]
                return horizontal / 1000, values / normalization, derivative / normalization

            solved = root(system, [speed.real, speed.imag], tol=1e-11)
            speed = complex(*solved.x)
        horizontal, profile, derivative = system(solved.x, True)
        assert horizontal.imag > 0 and horizontal.real > 0
        if previous is not None:
            assert abs(np.vdot(previous, profile)) > 0.95 * np.linalg.norm(
                previous
            ) * np.linalg.norm(profile)
        previous = profile
        results.append((horizontal, profile, derivative))
    horizontal, profiles, derivatives = map(np.asarray, zip(*results))
    print(mode, index, 2 * np.pi / horizontal[50].real, horizontal[50].imag, flush=True)
    assert WEIGHTS @ np.linalg.norm(profiles[:, -1], axis=1) < 1e-5
    return horizontal, profiles, derivatives


def check(mode, roots, records=None):
    times = np.arange(1, 2001) * 0.01
    horizontal, profiles, _ = roots
    offsets = np.r_[surface.OFFSETS, np.repeat(surface.OFFSETS[4], 8)]
    depth = np.r_[np.zeros(9, int), np.arange(1, 9) * 6]
    phase = np.exp(1j * horizontal[:, None] * offsets) * WEIGHTS[:, None]
    expected = (
        np.exp(-2j * np.pi * times[:, None] * FREQUENCIES)
        @ (phase[:, :, None] * profiles[:, depth]).reshape(len(horizontal), -1)
    ).real.reshape(len(times), 17, 3)
    love = mode == "Love"
    component = 1 if love else 2
    observed = expected if records is None else records["displacement"]
    norm = np.linalg.norm
    if records is not None:
        np.testing.assert_allclose(records["time_s"], times, atol=2e-6, rtol=1e-6)
        assert observed.dtype == np.float64
        assert norm(observed[:, 9:] - expected[:, 9:]) <= 0.02 * norm(expected[:, 9:])
        assert norm(observed[:, :, [0, 2] if love else [1]]) <= 0.001 * norm(expected)
        for axis in [1] if love else [0, 2]:
            target = expected[:, :9, axis]
            assert np.all(
                norm(observed[:, :9, axis] - target, axis=0) <= 0.02 * norm(target, axis=0)
            )
    for index in (40, 50, 60):
        omega = 2 * np.pi * FREQUENCIES[index]
        spectrum = np.exp(1j * omega * times) @ observed[:, :9, component]
        slope = np.polyfit(surface.OFFSETS, np.unwrap(np.angle(spectrum)), 1)[0]
        attenuation = -np.polyfit(surface.OFFSETS, np.log(abs(spectrum)), 1)[0]
        errors = np.abs(
            [horizontal[index].real / slope - 1, attenuation / horizontal[index].imag - 1]
        )
        print(mode, FREQUENCIES[index], errors)
        assert np.all(errors <= ([0.0005, 0.005] if records is None else [0.005, 0.05]))
    return observed


def main(action, destination):
    import threading

    from results.elastic.packet import ROOT
    from results.elastic.preflight import sample

    for mode, index in (
        [("Rayleigh", 1)]
        if action == "pilot"
        else [(name, branch_index) for name in ("Love", "Rayleigh") for branch_index in (0, 1)]
    ):
        roots = branch(mode, index)
        check(mode, roots)
        if action == "reference":
            continue

        def simulate(solver_dt, steps=None):
            return surface.simulate(
                mode,
                roots,
                ROOT / "bin/sem_interface_cuda",
                layers=LAYERS,
                solver_dt=solver_dt,
                steps=steps,
                archive=destination / f"{mode}-{index}-{solver_dt}-{steps}",
            )

        if action == "pilot":
            stop = threading.Event()
            peaks = [0, 0]
            monitor = threading.Thread(target=sample, args=(stop, peaks))
            monitor.start()
            try:
                for steps in (50, 300):
                    data = simulate(0.002, steps)
                    assert np.isfinite(data["displacement"]).all()
            finally:
                stop.set()
                monitor.join()
            print("mode peaks MiB", peaks)
        else:
            first, second = [check(mode, roots, simulate(step)) for step in (0.002, 0.001)]
            assert np.linalg.norm(first - second) <= 0.002 * np.linalg.norm(first)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
