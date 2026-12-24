"""Reference material conversion and time-domain sampling for the GPU baseline."""

import numpy as np


def loh_model(settings, align=True):
    depth = settings["interface_depth_m"]
    rows = []
    for thickness, position in [(depth / 1000, 0), (0, depth + 1)]:
        shear, longitudinal, density = [
            float(settings[key](0, 0, position)) / 1000
            for key in ("vs_m_s", "vp_m_s", "density_kg_m3")
        ]
        shear_q = longitudinal_q = 1e9
        if "q_mu" in settings:
            if settings["q_kappa"] < 1e8:
                raise ValueError("LOH conversion assumes lossless bulk modulus")
            shear_q = float(settings["q_mu"](position))
            longitudinal_q = shear_q * 0.75 * (longitudinal / shear) ** 2
            if align:
                # PyFK uses 1 Hz. Match the real part of its complex velocity at the SEM anchor.
                correction = np.log(settings["attenuation_reference_frequency_hz"]) / np.pi
                shear /= 1 + correction / shear_q
                longitudinal /= 1 + correction / longitudinal_q
        rows.append([thickness, shear, longitudinal, density, shear_q, longitudinal_q])
    return np.array(rows)


def predict(reference, source, point, times, force_times, force, velocity, interval, depths):
    fine = np.arange(round(10.24 / interval)) * interval
    signal = np.interp(fine, force_times, force, right=0)
    traces = []
    for depth in depths:
        location = source.copy()
        location[2] = depth
        impulse = reference.compute_green_tensor(
            location, point, fine, samples_before_first_arrival=round(1 / interval)
        )
        response = np.stack(
            [np.convolve(impulse[:, k, 2], signal)[: len(fine)] * interval for k in range(3)],
            axis=1,
        )
        if velocity:
            response = np.gradient(response, interval, axis=0)
        traces.append(np.stack([np.interp(times, fine, c) for c in response.T], axis=1))
    # Quadratic extrapolation to zero depth from three geometrically spaced depths.
    if len(traces) == 1:
        return traces[0]
    if len(traces) != 3 or not depths[0] == 2 * depths[1] == 4 * depths[2]:
        raise ValueError("Expected depths 4h, 2h, h")
    return (traces[0] - 6 * traces[1] + 8 * traces[2]) / 3
