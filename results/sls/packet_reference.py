"""Finite-window plane packets with exp(i k.x - i omega t) and real transverse k."""

from dataclasses import dataclass
from functools import cached_property
from importlib import import_module

import numpy as np
from scipy.signal import czt

from examples._shared.sls_reference import modulus

interface = import_module("examples.verification.visco-interface.run")
Medium = interface.ViscoelasticMedium
BACKGROUND = Medium(5000, 3000, 2700, 25, 35)
SAMPLE = 0.01


def moduli(medium, frequencies):
    stress, shear, bulk = medium.sls_parameters()[:3]
    density = medium.density_kg_m3
    shear_ref = density * medium.vs_ref_m_s**2
    bulk_ref = density * medium.vp_ref_m_s**2 - 4 * shear_ref / 3
    shear_star = modulus(-frequencies, stress, shear, shear_ref, medium.reference_hz)
    bulk_star = modulus(-frequencies, stress, bulk, bulk_ref, medium.reference_hz)
    return shear_star, bulk_star - 2 * shear_star / 3


def speed_limit(medium):
    shear, lame, _ = medium.sls_parameters()[-3:]
    return np.sqrt((lame + 2 * shear) / medium.density_kg_m3)


@dataclass(frozen=True)
class Packet:
    mode: str
    angle: float
    frequency: float
    left: Medium = BACKGROUND
    branch: str = ""
    offset: int = 0

    @property
    def right(self):
        return interface.MEDIUM2 if self.branch else self.left

    @property
    def label(self):
        return f"{self.mode}-{self.angle:.4f}-{self.frequency:g}Hz-Q{self.left.q_mu:g}"

    @property
    def sigma(self):
        return self.frequency * min(0.08, (1 - np.sin(np.deg2rad(self.angle))) / 9)

    @property
    def width(self):
        speed = self.left.vp_ref_m_s if self.mode == "P" else self.left.vs_ref_m_s
        return speed * np.cos(np.deg2rad(self.angle)) / (2 * np.pi * self.sigma)

    @cached_property
    def tangent(self):
        shear, lame = moduli(self.left, np.array(self.frequency))
        speed = np.sqrt(
            (lame + 2 * shear if self.mode == "P" else shear) / self.left.density_kg_m3
        )
        return (2 * np.pi * self.frequency / speed).real * np.sin(np.deg2rad(self.angle))

    @property
    def duration(self):
        # Resolve the slow near-critical tail before projecting the complex coefficients.
        tail = 36 if self.branch and self.offset == 0 else 12
        return np.ceil((12 / (2 * np.pi * self.sigma) + tail) / SAMPLE) * SAMPLE

    @property
    def samples(self):
        return np.arange(1, round(self.duration / SAMPLE) + 1) * SAMPLE

    @cached_property
    def exact(self):
        return interface.solve_visco_zoeppritz(
            self.left, self.right, 2 * np.pi * self.frequency, self.tangent, self.mode
        )

    @cached_property
    def positions(self):
        if not self.branch:
            return np.array([-250.0, -1250.0, -2250.0])
        positions = [0.0, -250.0, 250.0]
        if self.offset > 0:
            sign = -1 if self.branch == "r_p" else 1
            decay = self.exact["kx_" + self.branch.replace("_", "")[:2]].imag
            positions.extend(sign * np.linspace(0.25, 1.25, 5) / decay)
        return np.array(positions)

    def spectrum(self, count):
        coordinate = np.linspace(-8, 8, count)
        weights = np.exp(-(coordinate**2) / 2)
        return self.frequency + self.sigma * coordinate, weights / weights.sum()


def transitions():
    for mode, branch, velocity in (
        ("P", "t_p", 5200),
        ("SV", "t_p", 5200),
        ("SV", "r_p", 4000),
        ("SV", "t_s", 3100),
        ("SH", "t_sh", 3100),
    ):
        angle = np.rad2deg(np.arcsin((4000 if mode == "P" else 2400) / velocity))
        for offset in (-4, 0, 4):
            yield Packet(mode, float(angle + offset), 2, interface.MEDIUM1, branch, offset)


def eigenfield(medium, frequencies, tangent, mode, sign):
    """Return normal wavenumber and unit-amplitude displacement, traction and strain."""
    shear, lame = moduli(medium, frequencies)
    total = (
        2
        * np.pi
        * frequencies
        * np.sqrt(medium.density_kg_m3 / (lame + 2 * shear if mode == "P" else shear))
    )
    normal = sign * np.sqrt(total**2 - tangent**2)
    zero = np.zeros_like(total)
    if mode == "P":
        polarization = np.column_stack((normal / total, tangent / total, zero))
    elif mode == "SV":
        polarization = np.column_stack((-tangent / total, normal / total, zero))
    else:
        polarization = np.column_stack((zero, zero, np.ones_like(total)))
    normal_gradient = 1j * normal[:, None] * polarization
    transverse_gradient = 1j * tangent * polarization
    strain = np.column_stack(
        (
            normal_gradient[:, 0],
            transverse_gradient[:, 1],
            zero,
            (normal_gradient[:, 1] + transverse_gradient[:, 0]) / 2,
            normal_gradient[:, 2] / 2,
            transverse_gradient[:, 2] / 2,
        )
    )
    traction = 2 * shear[:, None] * strain[:, [0, 3, 4]]
    traction[:, 0] += lame * strain[:, :3].sum(axis=1)
    rotation = (normal_gradient[:, 1] - transverse_gradient[:, 0]) / 2
    return (
        normal,
        np.column_stack((polarization, traction, strain[:, :3].sum(axis=1), rotation)),
        strain,
    )


def initial_profiles(case, positions):
    """Incident field only. No theoretical outgoing mode is injected."""
    frequencies, weights = case.spectrum(961)
    normal, fields, strain = eigenfield(case.left, frequencies, case.tangent, case.mode, 1)
    displacement = fields[:, :3]
    derivative = -2j * np.pi * frequencies[:, None]
    stress, _, _, shear_weights, bulk_weights, shear, _, bulk = case.left.sls_parameters()
    trace = strain[:, :3].sum(axis=1)
    strain[:, :2] -= trace[:, None] / 3
    strain[:, 2] = trace
    forcing = np.repeat(2 * shear * shear_weights[:, None], 6, axis=1)
    forcing[:, 2] = bulk * bulk_weights
    # (1 + tau_sigma * d/dt) R = forcing * strain, with d/dt = -i omega.
    memory = strain[:, None, :] * forcing / (1 + derivative * stress)[:, :, None]
    basis = np.column_stack(
        (
            displacement,
            derivative * displacement,
            derivative**2 * displacement,
            memory.reshape(len(normal), 18),
            strain,
        )
    )

    # Do not extend the damped incident plane exponentially towards minus infinity.
    edges = np.array([-8.0, 6.0]) * case.width

    def synthesize(distance):
        return np.exp(1j * distance[:, None] * normal) @ (weights[:, None] * basis)

    active = (positions >= -14 * case.width) & (positions < 0)
    profile = np.zeros((len(positions), basis.shape[1]), complex)
    profile[active] = synthesize(positions[active] + 6 * case.width)
    edge = synthesize(edges)
    for group in (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 27), slice(27, None)):
        peak = abs(profile[:, group]).max()
        if peak:
            assert abs(edge[:, group]).max() / peak < 1e-6
    return profile


def modes(case, frequencies):
    # Balance traction and displacement when projecting the interface state.
    impedance = case.left.density_kg_m3 * case.left.vp_ref_m_s * 2 * np.pi * case.frequency
    indices = [2, 5] if case.mode == "SH" else [0, 1, 3, 4]
    branches = (
        {"r_sh": "SH", "t_sh": "SH"}
        if case.mode == "SH"
        else {"r_p": "P", "r_s": "SV", "t_p": "P", "t_s": "SV"}
    )
    waves = {}
    for name, mode in {"inc": case.mode, **branches}.items():
        medium = case.right if name.startswith("t_") else case.left
        normal, fields, _ = eigenfield(
            medium, frequencies, case.tangent, mode, -1 if name.startswith("r_") else 1
        )
        fields[:, 3:6] /= impedance
        waves[name] = (normal, fields)
    return waves, indices, impedance


def reference(case, count):
    """Integrate outgoing waves by continuity, independently of the scalar P1 solve."""
    frequencies, weights = case.spectrum(count)
    waves, indices, impedance = modes(case, frequencies)
    columns = [
        (-1 if name.startswith("t_") else 1) * fields[:, indices]
        for name, (_, fields) in waves.items()
        if name != "inc"
    ]
    normal, incident = waves["inc"]
    coefficients = np.linalg.solve(np.stack(columns, axis=2), -incident[:, indices, None])[:, :, 0]
    amplitudes = np.column_stack((np.ones(count), coefficients))
    for index, name in enumerate(waves):
        if name != "inc":
            np.testing.assert_allclose(amplitudes[count // 2, index], case.exact[name], atol=1e-10)
    # One station exactly on the weld retains two element-local tractions.
    positions = np.insert(case.positions, 0, 0.0)
    right = positions > 0
    right[1] = True
    spectrum = np.zeros((count, len(positions), 8), complex)
    for index, (name, (normal_mode, fields)) in enumerate(waves.items()):
        mask = right if name.startswith("t_") else ~right
        phase = np.exp(1j * normal_mode[:, None] * positions[mask])
        spectrum[:, mask, :] += (
            fields[:, None, :] * (phase * amplitudes[:, index, None])[:, :, None]
        )
    spectrum[:, :, 3:6] *= impedance
    # The receiver lies at one eighth of the tangential period.
    phase = normal * 6 * case.width + np.pi / 4
    spectrum *= (weights * np.exp(1j * phase))[:, None, None]
    ratio = np.exp(-2j * np.pi * (frequencies[1] - frequencies[0]) * SAMPLE)
    samples = czt(
        spectrum * np.exp(-2j * np.pi * frequencies * SAMPLE)[:, None, None],
        m=len(case.samples),
        w=ratio,
        axis=0,
    )
    return (
        samples * np.exp(-2j * np.pi * frequencies[0] * (case.samples - SAMPLE))[:, None, None]
    ).real


def projection(case, records):
    waves, indices, impedance = modes(case, np.array([case.frequency]))
    transformed = np.einsum(
        "t,tsc->sc", np.exp(2j * np.pi * case.frequency * case.samples), records
    )
    transformed[:, 3:6] /= impedance
    amplitudes = {}
    for right in (False, True):
        labels = [name for name in waves if name.startswith("t_") == right]
        basis = np.stack([waves[name][1][0, indices] for name in labels], axis=1)
        amplitudes.update(
            zip(labels, np.linalg.lstsq(basis, transformed[int(right), indices], rcond=None)[0])
        )
    incident = amplitudes.pop("inc")
    decay_error = 0.0
    if case.offset > 0:
        component = {"r_p": 6, "t_p": 6, "t_s": 7, "t_sh": 2}[case.branch]
        distance = abs(case.positions[3:])
        fitted = -np.polyfit(distance, np.log(abs(transformed[4:, component])), 1)[0]
        expected = case.exact["kx_" + case.branch.replace("_", "")[:2]].imag
        decay_error = abs(fitted / expected - 1)
    return {name: amp / incident for name, amp in amplitudes.items()}, decay_error


def coefficient_errors(observed, expected):
    if abs(expected) < 0.05:
        return abs(observed - expected) / 0.001, 0.0
    return abs(abs(observed / expected) - 1) / 0.02, abs(np.angle(observed / expected)) / 0.02


def verify_reference():
    for case in transitions():
        initial_profiles(case, np.arange(-15 * case.width, 1.0, 500.0))
        coarse = reference(case, 961)
        fine = reference(case, 1921)
        change = max(
            np.max(
                np.linalg.norm(coarse[:, :, group] - fine[:, :, group], axis=(0, 2))
                / np.linalg.norm(fine[:, :, group], axis=(0, 2))
            )
            for group in (slice(0, 3), slice(3, 6))
        )
        amplitudes, decay = projection(case, fine)
        normalized = max(
            max(coefficient_errors(value, case.exact[name])) for name, value in amplitudes.items()
        )
        print(
            case.label,
            "quadrature",
            change,
            "fraction of coefficient tolerance",
            normalized,
            "decay",
            decay,
        )
        assert change <= 0.002 and normalized <= 0.1 and decay <= 0.005
