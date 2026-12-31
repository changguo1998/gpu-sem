"""Frequency-domain elastic partial waves using exp(-i omega time)."""

import numpy as np
from scipy.special import eval_legendre, h1vp, hankel1, jvp, spherical_jn, spherical_yn

from .geometry import receivers


def canyon_field(frequency, angle, degree, shear_speed=2.5):
    points = receivers("canyon") / 1000
    radial = np.linalg.norm(points[:, [0, 2]], axis=1)
    azimuth = np.arctan2(points[:, 2], points[:, 0])
    wavenumber = 2 * np.pi * frequency[:, None] / shear_speed
    incidence = np.deg2rad(angle) - np.pi / 2
    result = sum(
        np.exp(
            1j
            * wavenumber
            * (points[:, 0] * np.cos(incidence) + sign * points[:, 2] * np.sin(incidence))
        )
        for sign in (-1, 1)
    )
    for order in range(degree + 1):
        coefficient = (2 if order == 0 else 4) * 1j**order * np.cos(order * incidence)
        result -= (
            coefficient
            * jvp(order, wavenumber)
            / h1vp(order, wavenumber)
            * hankel1(order, wavenumber * radial)
            * np.cos(order * azimuth)
        )
    return result * np.exp(2j * np.pi * frequency[:, None] * 2)


BACKGROUND = (4.0, 2.5, 2.5)
INCLUSION = (3.0, 1.8, 2.2)


def basis(omega, order, radius, medium, mode, outgoing):
    primary, shear, density = medium
    modulus = density * shear**2
    coupling = order * (order + 1)
    wavenumber = omega / (primary if mode == "P" else shear)
    argument = wavenumber * radius

    def radial(derivative):
        value = spherical_jn(order, argument, derivative)
        if outgoing:
            value = value + 1j * spherical_yn(order, argument, derivative)
        return value

    value = radial(False)
    gradient = wavenumber * radial(True)
    curvature = (coupling / radius**2 - wavenumber**2) * value - 2 * gradient / radius
    if mode == "T":
        return np.stack([value, modulus * (gradient - value / radius)], axis=-1)
    if mode == "P":
        normal, tangent = gradient, value / radius
        normal_gradient, tangent_gradient = curvature, (gradient - tangent) / radius
        divergence = -(wavenumber**2) * value
    else:
        normal, tangent = coupling * value / radius, gradient + value / radius
        normal_gradient = coupling * (gradient - value / radius) / radius
        tangent_gradient = curvature + normal_gradient / coupling
        divergence = 0
    pressure = (density * primary**2 - 2 * modulus) * divergence + 2 * modulus * normal_gradient
    traction = modulus * (tangent_gradient + (normal - tangent) / radius)
    return np.stack([normal, tangent, pressure, traction], axis=-1)


def coefficients(omega, order, mode, medium):
    # Match both displacement and traction at unit radius.
    coupled = order * (order + 1)
    speed = BACKGROUND[0 if mode == "P" else 1]
    amplitude = (2 * order + 1) * 1j ** (order - 1) * speed / omega
    if mode == "S":
        amplitude /= coupled

    def match(modes, incident, scale):
        columns = [basis(omega, order, 1, BACKGROUND, name, True) for name in modes]
        columns.extend(-basis(omega, order, 1, medium, name, False) for name in modes)
        matrix = np.stack(columns, axis=-1)
        rhs = -basis(omega, order, 1, BACKGROUND, incident, False) * scale[:, None]
        if not order:
            matrix = matrix[:, ::2]
            rhs = rhs[:, ::2]
        magnitude = np.max(abs(matrix), axis=1)
        solution = (
            np.linalg.solve(matrix / magnitude[:, None, :], rhs[..., None])[..., 0] / magnitude
        )
        return solution.T

    if not order:
        external, internal = match(["P"], mode, amplitude)
        return [(external, 0, 0), (internal, 0, 0)]
    primary, shear, inner_primary, inner_shear = match(["P", "S"], mode, amplitude)
    twist = inner_twist = 0
    if mode == "S":
        twist, inner_twist = match(["T"], "T", -1j * omega / speed * amplitude)
    return [(primary, shear, twist), (inner_primary, inner_shear, inner_twist)]


def sphere_field(frequency, mode, degree, medium=INCLUSION):
    omega = 2 * np.pi * frequency
    points = receivers("sphere") / 1000
    primary = mode == "P"
    speed = 4 if primary else 2.5
    result = np.zeros((len(omega), len(points), 7), complex)
    result[:, :18, 2 if primary else 0] = np.exp(1j * omega[:, None] * points[:18, 2] / speed)
    result[:, :18, 3 if primary else 5] = (
        result[:, :18, 2 if primary else 0] * 1j * omega[:, None] / speed * (1 if primary else 0.5)
    )
    # Assemble outgoing and transmitted spherical harmonics separately.
    for order in range(0 if primary else 1, degree + 1):
        amplitudes = coefficients(omega, order, mode, medium)
        for index, (radius, subset, material) in enumerate(
            [(2.0, slice(18), BACKGROUND), (0.6, slice(18, None), medium)]
        ):
            normal = points[subset] / radius
            cosine = normal[:, 2]
            sine = np.sqrt(1 - cosine**2)
            azimuth = np.arctan2(normal[:, 1], normal[:, 0])
            transverse = np.stack(
                [-np.sin(azimuth), np.cos(azimuth), np.zeros_like(sine)], axis=-1
            )
            polar = np.cross(transverse, normal)
            polynomial = eval_legendre(order, cosine)
            derivative = (
                order * (eval_legendre(max(0, order - 1), cosine) - cosine * polynomial) / sine
            )
            if primary:
                harmonic = polynomial
                tangent = -derivative[:, None] * polar
            else:
                harmonic = derivative * np.cos(azimuth)
                slope = order * (order + 1) * polynomial - cosine / sine * derivative
                tangent = (slope * np.cos(azimuth))[:, None] * polar - (
                    derivative / sine * np.sin(azimuth)
                )[:, None] * transverse
                toroidal = (slope * np.sin(azimuth))[:, None] * transverse - (
                    derivative / sine * np.cos(azimuth)
                )[:, None] * polar
            radial = normal * harmonic[:, None]
            pressure, shear, twist = amplitudes[index]

            def vector(field):
                return field[:, 0, None, None] * radial + field[:, 1, None, None] * tangent

            compressional = basis(omega, order, radius, material, "P", not index)
            displacement = pressure[:, None, None] * vector(compressional)
            result[:, subset, 3] -= (
                pressure * (omega / material[0]) ** 2 * compressional[:, 1] * radius
            )[:, None] * harmonic
            if order:
                poloidal = basis(omega, order, radius, material, "S", not index)
                potential = basis(omega, order, radius, material, "T", not index)[:, 0]
                displacement += shear[:, None, None] * vector(poloidal)
                curl = -(shear * (omega / material[1]) ** 2 * potential)[:, None, None] * np.cross(
                    normal, tangent
                )
                if not primary:
                    displacement += (twist * potential)[:, None, None] * toroidal
                    curl -= twist[:, None, None] * (
                        poloidal[:, 0, None, None]
                        * (normal * (derivative * np.sin(azimuth))[:, None])
                        + poloidal[:, 1, None, None] * np.cross(toroidal, normal)
                    )
                result[:, subset, 4:] += curl * 0.5
            result[:, subset, :3] += displacement
    result[:, :, 3:] /= 1000
    return result * np.exp(1j * omega * 7 / speed)[:, None, None]


def reference(kind, mode, degree=40, period=64):
    steps = period * 500
    frequency = np.arange(1, 4 * period + 1) / period
    field = (sphere_field if kind == "sphere" else canyon_field)(frequency, mode, degree)
    spectrum = 2 / np.sqrt(np.pi) * frequency**2 * np.exp(-(frequency**2)) * 500e-6
    coefficients = np.zeros((len(frequency) + 1, *field.shape[1:]), complex)
    coefficients[1:] = field.conj() * spectrum.reshape((-1,) + (1,) * (field.ndim - 1))
    return np.fft.irfft(coefficients, n=steps, axis=0)[1 : (2751 if kind == "sphere" else 2501)]
