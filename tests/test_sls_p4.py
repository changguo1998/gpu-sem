"""P4 measurement controls independent of CUDA and external PyFK runs."""

from dataclasses import replace

import numpy as np
import pytest

from results.sls import broadband, packet_scan
from results.sls.packet_grid import geometry
from results.sls.packet_reference import (
    BACKGROUND,
    Medium,
    Packet,
    coefficient_errors,
    eigenfield,
    initial_profiles,
    projection,
    reference,
    speed_limit,
    transitions,
)
from results.sls.packet_scan import check_interface, jobs, normal_impedance, reflection_metrics
from results.sls.point_source import DISTANCES, recommend, reflection_bound


def test_nonfinite_packet_keeps_control_and_fails_scan(tmp_path, monkeypatch):
    case = Packet("P", 55, 1)
    calls = []

    def divergent(packet, destination, **options):
        calls.append(destination.name)
        if not options.get("expanded"):
            raise FloatingPointError("nonfinite packet")
        return np.zeros((len(packet.samples), 3, 8))

    monkeypatch.setattr(packet_scan, "packet_record", divergent)
    monkeypatch.setattr(packet_scan, "absorption_cases", lambda: [(case, "base", {})])
    with pytest.raises(AssertionError, match="nonfinite packet"):
        packet_scan.reflections(tmp_path)
    assert calls == ["base", "base-expanded"]
    assert len((tmp_path / "reflections.csv").read_text().splitlines()) == 1


def test_matrix():
    boundary = list(jobs(False))
    critical = list(jobs(True))
    assert len(boundary) == 78 and len(critical) == 30
    for cases in (boundary, critical):
        assert len({(case.label, label) for case, label, _ in cases}) == len(cases)
        for case, _, parameters in cases:
            spacing = parameters.get("spacing", 500.0)
            thickness = parameters.get("thickness", 2500.0)
            dimensions, sizes, origin = geometry(
                case, spacing, parameters.get("expanded", False), thickness
            )
            limit = case.duration * max(speed_limit(case.left), speed_limit(case.right))
            assert 2 * origin - 14 * case.width - max(abs(case.positions)) > limit
            if parameters.get("expanded") or case.branch:
                far_edge = dimensions[0] * sizes[0] - origin - (0 if case.branch else thickness)
                assert 2 * far_edge - max(abs(case.positions)) > limit
            if not case.branch:
                assert sizes[0] * round(thickness / spacing) == thickness


@pytest.mark.parametrize("mode", ["P", "SV", "SH"])
def test_initial_memory_reproduces_complex_traction(mode):
    case = Packet(mode, 30, 2)
    frequencies, weights = case.spectrum(961)
    _, fields, _ = eigenfield(case.left, frequencies, case.tangent, mode, 1)
    expected = weights @ fields[:, 3:6]
    center = initial_profiles(case, np.array([-6 * case.width]))[0]
    memory = center[9:27].reshape(3, 6).sum(axis=0)
    shear, _, bulk = case.left.sls_parameters()[5:]
    stress = 2 * shear * center[27:] - memory
    traction = stress[[0, 3, 4]]
    traction[0] += bulk * center[29] - memory[2]
    np.testing.assert_allclose(traction, expected, rtol=1e-11, atol=1e-6)


def test_initial_motion_does_not_include_predicted_reflection():
    for packet in transitions():
        positions = np.r_[np.arange(-14 * packet.width, -1, 500.0), 0.0, 250.0]
        initial = initial_profiles(packet, positions)
        assert np.max(abs(initial[:, :3])) > 0.1
        assert np.max(abs(initial[:, 9:27])) > 0
        np.testing.assert_array_equal(initial[-2:], 0.0)


@pytest.mark.parametrize("case", [case for case in transitions() if case.offset == 4])
def test_interface_measurements(case):
    synthetic = reference(case, 961)
    assert check_interface(case, synthetic, synthetic)
    delayed = np.roll(synthetic, 1, axis=0)
    assert not check_interface(case, delayed, synthetic)
    corrupted = synthetic.copy()
    corrupted[:, 4:, :] *= np.linspace(1, 0.5, 5)[None, :, None]
    assert projection(case, corrupted)[1] > 0.05


def test_phase_and_weak_branch():
    assert max(coefficient_errors(0.5 * np.exp(0.03j), 0.5)) > 1
    assert max(coefficient_errors(0.0009j, 0.0)) < 1
    assert max(coefficient_errors(0.002, 0.0)) > 1


@pytest.mark.parametrize("mode", ["P", "SV", "SH"])
def test_normal_reflection(mode):
    case = Packet(mode, 0, 2)
    lossless = replace(case, left=replace(BACKGROUND, q_mu=np.inf, q_kappa=np.inf))
    assert abs(normal_impedance(lossless)) < 1e-12
    expected = normal_impedance(case)
    assert abs(expected) > 0.005
    # Supply a known reflected wave and check recovery back at the entrance.
    times = case.samples
    signal = np.exp(-2j * np.pi * case.frequency * times) * np.sin(np.pi * times / times[-1]) ** 4

    def records(sign, coefficient):
        normal, field, _ = eigenfield(case.left, np.array([case.frequency]), 0.0, mode, sign)
        spectrum = np.exp(1j * normal * case.positions) * coefficient
        return (signal[:, None, None] * spectrum[None, :, None] * field).real

    control = records(1, 1)
    result = reflection_metrics(case, control + records(-1, expected), control)
    np.testing.assert_allclose(result[:, 2] * np.exp(1j * result[:, 3]), expected, atol=1e-8)
    assert result[:, 4].max() < 1e-10


def test_distance_requires_larger_cases_and_total_accuracy():
    records = {distance: np.array([[0.005, 0.01, 0.9995]]) for distance in DISTANCES}
    assert recommend(records, 0.01) == 0
    records[2][0, 0] = 0.015
    assert recommend(records, 0.01) == 4
    records[8][0, 1] = 0.03
    assert recommend(records, 0.01) is None


@pytest.mark.parametrize("name", broadband.NAMES)
@pytest.mark.parametrize("lossless", [False, True])
def test_layer_arrivals(name, lossless):
    axes = broadband.axes(6)
    depths = axes[2]
    materials = broadband.layers(name, lossless)
    speeds = np.array(
        [
            speed_limit(
                Medium(
                    primary * 1000, shear * 1000, density * 1000, shear_quality, bulk_quality, 2.25
                )
            )
            for _, shear, primary, density, shear_quality, bulk_quality in materials
        ]
    )
    indices = np.searchsorted(np.cumsum(materials[:-1, 0]) * 1000, (depths[1:] + depths[:-1]) / 2)
    assert reflection_bound(axes, [0.0, 0.0, 750.0], speeds[indices]) > 3.0
    # The nearest left image of the 1 km receiver is only 14 km away.
    uniform = np.full(len(indices), 5000.0)
    assert reflection_bound(axes, [0.0, 0.0, 750.0], uniform) == pytest.approx(2.8)


@pytest.mark.parametrize("name", broadband.NAMES)
def test_layer_geometry(name):
    materials = broadband.layers(name, False)
    for index in (4, 5, 6):
        horizontal, transverse, depths = broadband.axes(index)
        assert np.prod([len(horizontal) - 1, len(transverse) - 1, len(depths) - 1]) <= 77760
        np.testing.assert_allclose(horizontal[[4, -5]], [-6500, 9500])
        np.testing.assert_allclose(transverse[[4, -5]], [-8000, 8000])
        for depth in np.cumsum(materials[:-1, 0]) * 1000:
            assert np.isclose(depths, depth).any()
    lossless = broadband.relaxation(broadband.layers(name, True))
    np.testing.assert_array_equal(lossless[:, 0], lossless[:, 1])
    np.testing.assert_array_equal(lossless[:, 0], lossless[:, 2])


def test_broadband_rejects_missing_loss_and_high_frequency_error():
    signal = broadband.pulse(broadband.TIMES) / 1e18
    target = np.tile(signal[:, None, None], (1, 3, 2))
    no_loss = target * 1.1
    assert broadband.check_differences(target, target, no_loss, target, no_loss)
    assert not broadband.check_differences(no_loss, no_loss, no_loss, target, no_loss)
    measured = np.insert(target, 1, 0.0, axis=2)
    assert broadband.assess(measured, target, "exact")
    measured[:, 2, 0] += 0.003 * np.sin(2 * np.pi * 4.5 * broadband.TIMES)
    assert broadband.errors(measured[:, :, [0, 2]], target).max() < 0.02
    assert not broadband.assess(measured, target, "high frequency")


def test_wall_stability_limits():
    control = np.zeros((1500, 3, 3))
    control[0, :, 0] = 1
    measured = control.copy()
    measured[-600:, 0, 0] = 1e-4
    measured[-1200:, 1, 1] = 0.02
    measured[-1200:, 2, 2] = 1e-3
    measured[-600:, 2, 2] = 1e-4
    np.testing.assert_array_equal(
        packet_scan.stability_metrics(measured, control)[:, -1], [0, 0, 1]
    )


def test_critical_timestep_matrix():
    for case, label, options in jobs(True):
        assert (
            options["solver_dt"]
            == {"base": 0.001, "coarse": 0.002, "fine": 0.001, "half": 0.0005}[label]
        )
        assert options.get("spacing", 500) == (250 if label == "fine" else 500)
        assert label == "base" or case.offset > 0


def test_reject_unconstrained_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("SEM_SLS_PACKET_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="wall"):
        packet_scan.packet_record(Packet("P", 55, 1), tmp_path)
