# ruff: noqa: E402
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "PyFK"), str(base / "SeisCL/SeisCL/analytical"), str(base.parent)]
import pyfk
import viscoelastic as cl
from pyfk.gf.sls import moduli

from examples._shared.fk_model import predict
from examples.canonical.layer import reference
from preprocess.attenuation import compute_tau_from_q, compute_unrelaxed_modulus_scale

if base / "PyFK" not in Path(pyfk.__file__).parents:
    raise RuntimeError(f"Expected patched PyFK under {base / 'PyFK'}, got {pyfk.__file__}")


def verify_elastic_limit(label, sls_times):
    source_xyz_m = np.array([5778.0, 5278.0, 278.0], dtype=np.float64)
    receiver_xyz_m = np.array([5278.0, 5278.0, 0.0], dtype=np.float64)
    times_s = np.arange(0.0, 2.0, 0.05, dtype=np.float64)
    force_times_s = np.arange(0.0, 4.0, 0.005, dtype=np.float64)
    phase = np.pi * (force_times_s - 1.0)
    force_values = (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))

    elastic_pred = predict(
        reference,
        source_xyz_m,
        receiver_xyz_m,
        times_s,
        force_times_s,
        force_values,
        False,
        0.005,
        [source_xyz_m[2]],
    )
    config_factory = partial(pyfk.Config, sls_times=sls_times, sls_reference_hz=1.0)
    with patch.object(pyfk, "Config", config_factory):
        sls_pred = predict(
            reference,
            source_xyz_m,
            receiver_xyz_m,
            times_s,
            force_times_s,
            force_values,
            False,
            0.005,
            [source_xyz_m[2]],
        )

    if not (np.isfinite(elastic_pred).all() and np.linalg.norm(elastic_pred) > 0.0):
        raise RuntimeError(f"{label}: invalid elastic reference prediction")
    if not (np.isfinite(sls_pred).all() and np.linalg.norm(sls_pred) > 0.0):
        raise RuntimeError(f"{label}: invalid SLS reference prediction")
    rel_diff = np.linalg.norm(sls_pred - elastic_pred) / np.linalg.norm(elastic_pred)
    print(label, rel_diff, flush=True)
    np.testing.assert_allclose(
        sls_pred, elastic_pred, rtol=1e-8, atol=1e-8 * np.max(np.abs(elastic_pred))
    )
    return sls_pred


def stokes():
    x = np.array([3000.0, 4000.0, 2000.0])
    r = np.linalg.norm(x)
    n = x / r
    a, b = r / 5000, r / 3000
    g = np.pi**2

    def force(t):
        return (1 - 2 * g * t * t) * np.exp(-g * t * t)

    def derivative(t):
        return 2 * g * t * (2 * g * t * t - 3) * np.exp(-g * t * t)

    def primitive(t):
        return t * np.exp(-g * t * t)

    t = np.arange(1024) * 0.01 - 2
    for axis in range(3):
        p = n * n[axis]
        z = np.eye(3)[axis]
        v = cl.sls_3d(5000, 3000, 2700, 1, elastic, 0.01, [x], force(t), axis)[:, 0]
        u = t[:, None]
        ref = (
            p * derivative(u - a) / 5000**2
            + (z - p) * derivative(u - b) / 3000**2
            + (3 * p - z)
            * (a * force(u - a) - b * force(u - b) + primitive(u - a) - primitive(u - b))
            / r**2
        ) / (4 * np.pi * 2700 * r)
        displacement = cl.sls_3d(
            5000, 3000, 2700, 1, elastic, 0.01, [x], force(t), axis, "displacement"
        )[:, 0]
        exact = (
            p * force(u - a) / 5000**2
            + (z - p) * force(u - b) / 3000**2
            + (3 * p - z)
            * (
                a * primitive(u - a)
                - b * primitive(u - b)
                + (np.exp(-g * (u - b) ** 2) - np.exp(-g * (u - a) ** 2)) / (2 * g)
            )
            / r**2
        ) / (4 * np.pi * 2700 * r)
        disp_rel_err = float(np.linalg.norm(displacement - exact) / np.linalg.norm(exact))
        print("displacement", axis, disp_rel_err)
        if not (np.isfinite(v).all() and np.isfinite(displacement).all()):
            raise RuntimeError(f"Stokes axis {axis}: non-finite reference values")
        vel_ratio = float(np.linalg.norm(v) / np.linalg.norm(ref))
        vel_rel_err = float(np.linalg.norm(v - ref) / np.linalg.norm(ref))
        print("Stokes", axis, vel_ratio, vel_rel_err, flush=True)
        if disp_rel_err > 1.0e-12 or abs(vel_ratio - 1.0) > 1.0e-12 or vel_rel_err > 1.0e-12:
            raise RuntimeError(
                f"Stokes axis {axis} mismatch: disp_err={disp_rel_err:.3e}, "
                f"vel_ratio={vel_ratio:.16f}, vel_err={vel_rel_err:.3e}"
            )


def times(qs, qk):
    stress, shear = compute_tau_from_q(np.full((1, 1, 1, 1), qs), 1, 3, 1.0)
    _, bulk = compute_tau_from_q(np.full((1, 1, 1, 1), qk), 1, 3, 1.0)
    return np.stack([x.ravel() for x in (stress, shear, bulk)])


elastic = times(1e9, 1e9)


def sweep():
    model = pyfk.SeisModel(np.array([[0.0, 3.0, 5.0, 2.7, 100.0, 200.0]]))
    grid = 2 * np.pi * np.r_[0, np.geomspace(0.05, 3, 100), 1]
    omega = np.r_[grid, grid - 0.78125j]
    for qs, qk in [(20.0, 1e9), (1e9, 10.0), (20.0, 10.0), (1e9, 1e9)]:
        values = times(qs, qk)
        stress, shear, bulk = values

        def response(strain):
            scale = compute_unrelaxed_modulus_scale(stress, strain, 1.0)
            return (
                scale
                * np.sum(
                    (1 + 1j * omega[:, None] * strain) / (1 + 1j * omega[:, None] * stress), axis=1
                )
                / np.sum(strain / stress)
            )

        mu = 2.7 * 9 * response(shear)
        theory = np.stack([2.7 * 13 * response(bulk) + 4 * mu / 3, mu], axis=1)
        fk = np.array(moduli(model, values[None], 1.0, omega))[:, :, 0].T
        se = np.array([cl.sls_moduli(5000, 3000, 2700, 1.0, values, w) for w in omega]) / 1e9
        for result in (fk, se):
            np.testing.assert_allclose(result, theory, rtol=1e-13)
        print("moduli", qs, qk, max(np.max(abs(item / theory - 1)) for item in (fk, se)))


def layered():
    original = reference.LAYER_MODEL.copy()
    values = np.stack([times(20.0, 10.0), times(50.0, 100.0)])
    config = pyfk.Config(
        model=pyfk.SeisModel(original),
        source=pyfk.SourceModel(sdep=0.278, srcType="sf"),
        receiver_distance=[1.0],
        npt=128,
        dt=0.05,
        sls_times=values,
        sls_reference_hz=1.0,
    )
    np.testing.assert_array_equal(config.sls_times, values[[0, 0, 1]])
    data = np.array([trace.data for trace in pyfk.calculate_gf(config)[0]])
    if not (np.isfinite(data).all() and np.linalg.norm(data) > 0.0):
        raise RuntimeError("Layered PyFK SLS Green function is non-finite or zero")
    verify_elastic_limit("layer", np.stack([elastic, elastic]))
    try:
        reference.LAYER_MODEL = original[1:].copy()
        verify_elastic_limit("halfspace", elastic[None])
    finally:
        reference.LAYER_MODEL = original


if __name__ == "__main__":
    sweep()
    stokes()
    layered()
