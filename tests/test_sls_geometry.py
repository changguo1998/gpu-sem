"""P3 acceptance checks independent of production GPU runs."""

import numpy as np
import pytest

from results.elastic.geometry import receivers
from results.elastic.verify_geometry import groups
from results.sls.modes import branch, check
from results.sls.scattering import band, read, reference, relative


@pytest.mark.parametrize("mode", ["P", "S"])
def test_missing_sphere_loss(mode):
    elastic = reference("sphere", mode, elastic=True)
    target = reference("sphere", mode)
    for signal in groups("sphere", target - elastic):
        assert relative(np.zeros_like(signal), signal) > 0.10


def test_station_mismatch():
    with pytest.raises(AssertionError):
        read({"coords": receivers("sphere")[::-1]}, "sphere")


def test_step_band():
    times = np.arange(2750) * 0.002
    signal = np.sin(2 * np.pi * 2 * times)
    np.testing.assert_allclose(band(signal + np.sin(2 * np.pi * 12 * times)), signal, atol=1e-12)


@pytest.mark.parametrize("mode", ["Love", "Rayleigh"])
def test_wrong_branch(mode):
    fundamental = branch(mode, 0)
    overtone = branch(mode, 1)
    assert np.all(fundamental[0].real > overtone[0].real)
    measured = check(mode, overtone)
    with pytest.raises(AssertionError):
        check(mode, fundamental, dict(time_s=np.arange(1, 2001) * 0.01, displacement=measured))
