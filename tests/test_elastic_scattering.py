import numpy as np
import pytest

from results.elastic import verify_geometry
from results.elastic.scattering import BACKGROUND, receivers, reference, sphere_field
from results.elastic.verify_geometry import channels


@pytest.mark.parametrize("failure", [None, "SP64", "SS32", "PP32", "sampling"])
def test_sphere_precision_gate(monkeypatch, tmp_path, failure, capsys):
    calls = []
    signal = np.arange(1, 5, dtype=float)[:, None, None] * np.ones((1, 24, 7))
    monkeypatch.setattr(verify_geometry, "incident", lambda kind, mode: signal)
    monkeypatch.setattr(verify_geometry, "reference", lambda kind, mode: 2 * signal)

    def synthetic_record(directory, kind, count, mode, control, half, precision):
        double = precision == "bin-fp64"
        calls.append((directory, precision))
        displacement = signal.copy()
        if not control:
            displacement += signal * (1 + 0.2 / count)
            if half:
                if mode == "S" and (not double or failure == "SP64"):
                    displacement[:, :, 3] += 0.01 * signal[:, :, 3]
                if mode == "S" and not double and failure == "SS32":
                    displacement[:, :, 4:] += 0.01 * signal[:, :, 4:]
                if mode == "P" and failure == "PP32":
                    displacement[:, :, 3] += 0.01 * signal[:, :, 3]
        return {
            "coords": receivers(kind),
            "time_s": np.arange(4) + int(double and failure == "sampling"),
            "strain_station_index": np.arange(24),
            "displacement": displacement[:, :, :3],
            "divergence": displacement[:, :, 3:4],
            "rotation": displacement[:, :, 4:],
        }

    monkeypatch.setattr(verify_geometry, "solve", synthetic_record)
    if failure:
        with pytest.raises(AssertionError):
            verify_geometry.scatter(tmp_path, "sphere")
        return
    verify_geometry.scatter(tmp_path, "sphere")
    assert len(set(directory for directory, _ in calls)) == 20
    assert [precision for _, precision in calls] == ["bin"] * 16 + ["bin-fp64"] * 4
    output = capsys.readouterr().out
    assert "SP half-step FP32 diagnostic FAIL" in output
    assert "SP half-step FP64 acceptance PASS" in output


def test_canyon_vertical_incidence_pairs_equal_offsets():
    points = receivers("canyon")
    displacement = np.zeros((1, len(points), 3))
    displacement[0, :, 1] = np.abs(points[:, 0])
    channels("canyon", 0, {"displacement": displacement})
    displacement[0, 5, 1] *= 0.9
    with pytest.raises(AssertionError):
        channels("canyon", 0, {"displacement": displacement})


@pytest.mark.parametrize("mode", ["P", "S"])
def test_no_contrast(mode):
    frequency = np.arange(1, 81) / 20
    expected = sphere_field(frequency, mode, 40, BACKGROUND)
    speed = 4000 if mode == "P" else 2500
    wave = np.exp(2j * np.pi * frequency[:, None] * (receivers("sphere")[:, 2] + 7000) / speed)
    target = np.zeros_like(expected)
    target[:, :, 2 if mode == "P" else 0] = wave
    target[:, :, 3 if mode == "P" else 5] = (
        wave * 2j * np.pi * frequency[:, None] / speed * (1 if mode == "P" else 0.5)
    )
    np.testing.assert_allclose(expected, target, atol=1e-10, rtol=0)


@pytest.mark.parametrize(
    "kind,mode", [("sphere", "P"), ("sphere", "S"), ("canyon", 0), ("canyon", 30)]
)
def test_convergence(kind, mode):
    baseline = reference(kind, mode)
    for other in [reference(kind, mode, 32), reference(kind, mode, 40, 32)]:
        for selection in (
            [slice(None, 3), slice(3, 4), slice(4, None)] if kind == "sphere" else [slice(None)]
        ):
            error = np.linalg.norm((baseline - other)[..., selection]) / np.linalg.norm(
                baseline[..., selection]
            )
            print(kind, mode, error)
            assert error <= 0.002


def test_conforming_refinement():
    from results.elastic.geometry import canyon, sphere

    for geometry in ("sphere", "canyon"):
        errors = []
        for count in [8, 12, 16] if geometry == "sphere" else [6, 12, 24]:
            if geometry == "sphere":
                mesh, inside = sphere(count)
                connectivity = mesh.cells[0].data[inside]
                shell = connectivity[count**3 :].reshape(6, count, count, count // 4, 8)
                faces = shell[:, :, :, -1, 4:]
                centers = mesh.points[faces].mean(axis=-2)
            else:
                mesh = canyon(count, False)
                cells = mesh.cells[0].data[-4 * count**2 :].reshape(count, 4 * count, 8)
                centers = mesh.points[cells[0][:, [0, 4]]].mean(axis=1)[:, [0, 2]]
            errors.append(np.max(abs(np.linalg.norm(centers, axis=-1) - 1000)))
        print(geometry, "facet center errors (m)", errors)
        assert np.all(np.diff(errors) < 0)
