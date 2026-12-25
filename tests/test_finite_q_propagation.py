import h5py
import numpy as np
import pytest

from examples._shared.finite_q_propagation import (
    AMPLITUDE_RELATIVE_ERROR_LIMIT,
    LONGITUDINAL_AMPLITUDE_RELATIVE_ERROR_LIMIT,
    LONGITUDINAL_PHASE_ERROR_LIMIT_RAD,
    PHASE_ERROR_LIMIT_RAD,
    SLS_WAVEFORM_CORRELATION_MIN,
    SLS_WAVEFORM_RELATIVE_L2_LIMIT,
    SLS_WAVEFORM_SCALE_MAX,
    SLS_WAVEFORM_SCALE_MIN,
    analytical_coupled_relative_transfer,
    analytical_longitudinal_relative_transfer,
    analytical_relative_transfer,
    evaluate_sls_waveform_gate,
    evaluate_transfer_error,
    load_receiver_signals,
)

TAU_SIGMA_S = np.array([1.5915494309189535, 0.20546814802049992, 0.026525823848649224])
TAU_EPSILON_MU_S = np.array([1.990132281541118, 0.24760030595211538, 0.034294139543322895])


def test_analytical_relative_transfer_matches_worked_sls_result():
    transfer = analytical_relative_transfer(
        frequency_hz=2.0,
        near_distance_m=1500.0,
        far_distance_m=3000.0,
        density_kg_m3=2700.0,
        shear_modulus_unrelaxed_pa=26344864296.918156,
        bulk_modulus_unrelaxed_pa=35100000000.0,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_mu_s=TAU_EPSILON_MU_S,
    )

    assert abs(transfer) == pytest.approx(0.8477162798231204, rel=1.0e-12)
    assert np.angle(transfer) == pytest.approx(-0.20576866536609997, abs=1.0e-12)


def test_transfer_error_accepts_production_tolerances():
    expected = 0.85 * np.exp(-0.2j)
    measured = expected * 1.10 * np.exp(0.03j)

    result = evaluate_transfer_error(measured, expected)

    assert result.amplitude_relative_error == pytest.approx(0.10)
    assert result.phase_error_rad == pytest.approx(0.03)
    assert result.passed


def test_transfer_error_rejects_amplitude_or_phase_regression():
    expected = 0.85 * np.exp(-0.2j)

    amplitude_result = evaluate_transfer_error(
        expected * (1.0 + AMPLITUDE_RELATIVE_ERROR_LIMIT + 0.01), expected
    )
    phase_result = evaluate_transfer_error(
        expected * np.exp(1j * (PHASE_ERROR_LIMIT_RAD + 0.01)), expected
    )

    assert not amplitude_result.passed
    assert not phase_result.passed


def test_load_receiver_signals_reads_wavefield_map_schema(tmp_path):
    record_dir = tmp_path / "elastic_output"
    record_dir.mkdir(parents=True)
    coordinates = np.array([[1500.0, 500.0, 500.0], [3000.0, 500.0, 500.0]])
    partition_dir = tmp_path / "partitions"
    partition_dir.mkdir()
    with h5py.File(partition_dir / "partition_0.h5", "w") as partition:
        partition.create_group("field/cell").create_dataset(
            "coords", data=coordinates.reshape(1, 1, 1, 2, 3), compression=None
        )
    with h5py.File(record_dir / "wavefield_map_0.h5", "w") as wmap:
        wmap.attrs.update(
            n_output_cell=1, n_output_node=2, source_partition_start=0, source_partition_count=1
        )
        wmap.create_dataset(
            "output_cell_local", data=np.array([0], dtype=np.int32), compression=None
        )
        wmap.create_dataset(
            "output_node_rank", data=np.array([0, 1], dtype=np.int32), compression=None
        )
        wmap.create_dataset(
            "output_node_global_ids", data=np.array([0, 1], dtype=np.int64), compression=None
        )
        wmap.create_dataset(
            "output_cell2output_node", data=np.array([[0, 1]], dtype=np.int32), compression=None
        )

    for step, values in ((0, [1.0, 2.0]), (5, [3.0, 4.0])):
        with h5py.File(record_dir / f"record_0_{step}.h5", "w") as record:
            record.attrs["time_s"] = step * 0.008
            displacement = np.zeros((1, 2, 3))
            displacement[0, :, 1] = values
            record.create_dataset("displacement", data=displacement, compression=None)

    times_s, signals = load_receiver_signals(
        record_dir, receiver_xyz_m=coordinates, component=1, solver_dt_s=0.008
    )

    np.testing.assert_allclose(times_s, [0.0, 0.04])
    np.testing.assert_allclose(signals, [[1.0, 3.0], [2.0, 4.0]])


def test_load_receiver_signals_reads_merged_multi_partition_map(tmp_path):
    record_dir = tmp_path / "viscoelastic_output"
    record_dir.mkdir(parents=True)
    coords_p0 = np.array([[1000.0, 500.0, 500.0], [1500.0, 500.0, 500.0]])
    coords_p1 = np.array([[3000.0, 500.0, 500.0], [3500.0, 500.0, 500.0]])
    partition_dir = tmp_path / "partitions"
    partition_dir.mkdir()
    for rank, coords in ((0, coords_p0), (1, coords_p1)):
        with h5py.File(partition_dir / f"partition_{rank}.h5", "w") as partition:
            partition.create_group("field/cell").create_dataset(
                "coords", data=coords.reshape(1, 1, 1, 2, 3), compression=None
            )
    with h5py.File(record_dir / "wavefield_map_0.h5", "w") as wmap:
        wmap.attrs.update(
            n_output_cell=2, n_output_node=4, source_partition_start=0, source_partition_count=2
        )
        wmap.create_dataset(
            "output_cell_local", data=np.array([0, 1], dtype=np.int32), compression=None
        )
        wmap.create_dataset(
            "output_node_rank", data=np.array([0, 1, 2, 3], dtype=np.int32), compression=None
        )
        wmap.create_dataset(
            "output_node_global_ids", data=np.array([0, 1, 2, 3], dtype=np.int64), compression=None
        )
        wmap.create_dataset(
            "output_cell2output_node",
            data=np.array([[0, 1], [2, 3]], dtype=np.int32),
            compression=None,
        )

    for step, vals in ((0, [0.0, 1.0, 2.0, 0.0]), (5, [0.0, 3.0, 4.0, 0.0])):
        with h5py.File(record_dir / f"record_0_{step}.h5", "w") as record:
            record.attrs["time_s"] = step * 0.008
            displacement = np.zeros((1, 4, 3))
            displacement[0, :, 1] = vals
            record.create_dataset("displacement", data=displacement, compression=None)

    targets = np.array([[1500.0, 500.0, 500.0], [3000.0, 500.0, 500.0]])
    times_s, signals = load_receiver_signals(
        record_dir, receiver_xyz_m=targets, component=1, solver_dt_s=0.008
    )

    np.testing.assert_allclose(times_s, [0.0, 0.04])
    np.testing.assert_allclose(signals, [[1.0, 3.0], [2.0, 4.0]])


def test_longitudinal_relative_transfer_elastic_limit_and_independent_formula():
    elastic_transfer = analytical_longitudinal_relative_transfer(
        frequency_hz=1.0,
        near_distance_m=5000.0,
        far_distance_m=10000.0,
        density_kg_m3=2700.0,
        shear_modulus_unrelaxed_pa=2700.0 * 3000.0**2,
        bulk_modulus_unrelaxed_pa=2700.0 * 5000.0**2 - 4.0 / 3.0 * 2700.0 * 3000.0**2,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_kappa_s=TAU_SIGMA_S,
    )
    assert elastic_transfer == pytest.approx(1.0 + 0.0j, abs=1.0e-12)

    density = 2700.0
    shear_modulus = density * 3000.0**2
    bulk_unrelaxed = density * 5000.0**2 - 4.0 / 3.0 * shear_modulus
    frequency_hz = 1.0
    omega = 2.0 * np.pi * frequency_hz
    tau_ratio = TAU_EPSILON_MU_S / TAU_SIGMA_S
    weights = (tau_ratio - 1.0) / np.sum(tau_ratio)
    modulus_ratio = 1.0 - np.sum(weights / (1.0 + 1j * omega * TAU_SIGMA_S))

    def axial_reference(distance_m: float, kappa: complex) -> complex:
        shear_k = omega * np.sqrt(density / shear_modulus)
        pressure_k = omega * np.sqrt(density / (kappa + 4.0 * shear_modulus / 3.0))
        pressure_wave = np.exp(-1j * pressure_k * distance_m)
        shear_wave = np.exp(-1j * shear_k * distance_m)
        return (
            pressure_k**2 * pressure_wave / distance_m
            + 2.0
            * (
                shear_wave * (1.0 + 1j * shear_k * distance_m)
                - pressure_wave * (1.0 + 1j * pressure_k * distance_m)
            )
            / distance_m**3
        )

    expected = (
        axial_reference(10000.0, bulk_unrelaxed * modulus_ratio)
        / axial_reference(5000.0, bulk_unrelaxed * modulus_ratio)
    ) / (axial_reference(10000.0, bulk_unrelaxed) / axial_reference(5000.0, bulk_unrelaxed))

    measured = analytical_longitudinal_relative_transfer(
        frequency_hz=frequency_hz,
        near_distance_m=5000.0,
        far_distance_m=10000.0,
        density_kg_m3=density,
        shear_modulus_unrelaxed_pa=shear_modulus,
        bulk_modulus_unrelaxed_pa=bulk_unrelaxed,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_kappa_s=TAU_EPSILON_MU_S,
    )
    assert abs(measured) < 1.0
    assert measured == pytest.approx(expected, rel=1.0e-12, abs=1.0e-12)
    check = evaluate_transfer_error(
        measured,
        expected,
        amplitude_limit=LONGITUDINAL_AMPLITUDE_RELATIVE_ERROR_LIMIT,
        phase_limit_rad=LONGITUDINAL_PHASE_ERROR_LIMIT_RAD,
    )
    assert check.passed


def test_evaluate_sls_waveform_gate_accepts_and_rejects_boundaries():
    assert evaluate_sls_waveform_gate(0.0139, 1.0004, 0.99990)
    assert not evaluate_sls_waveform_gate(SLS_WAVEFORM_RELATIVE_L2_LIMIT + 0.001, 1.0, 0.9999)
    assert not evaluate_sls_waveform_gate(0.01, SLS_WAVEFORM_SCALE_MAX + 0.005, 0.9999)
    assert not evaluate_sls_waveform_gate(0.01, SLS_WAVEFORM_SCALE_MIN - 0.005, 0.9999)
    assert not evaluate_sls_waveform_gate(0.01, 1.0, SLS_WAVEFORM_CORRELATION_MIN - 0.0005)


def test_analytical_coupled_relative_transfer_limits_and_coupling():
    density = 2700.0
    mu_u = density * 3000.0**2
    kappa_u = density * 5000.0**2 - 4.0 / 3.0 * mu_u

    # Elastic limit returns unity for both modes.
    for mode, d_near, d_far in (("shear", 3000.0, 6000.0), ("longitudinal", 5000.0, 10000.0)):
        elastic = analytical_coupled_relative_transfer(
            frequency_hz=1.0,
            near_distance_m=d_near,
            far_distance_m=d_far,
            density_kg_m3=density,
            shear_modulus_unrelaxed_pa=mu_u,
            bulk_modulus_unrelaxed_pa=kappa_u,
            tau_sigma_s=TAU_SIGMA_S,
            tau_epsilon_mu_s=TAU_SIGMA_S,
            tau_epsilon_kappa_s=TAU_SIGMA_S,
            mode=mode,
        )
        assert elastic == pytest.approx(1.0 + 0.0j, abs=1.0e-12)

    # Pure shear matches analytical_relative_transfer exactly.
    pure_s = analytical_relative_transfer(
        frequency_hz=1.0,
        near_distance_m=3000.0,
        far_distance_m=6000.0,
        density_kg_m3=density,
        shear_modulus_unrelaxed_pa=mu_u,
        bulk_modulus_unrelaxed_pa=kappa_u,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_mu_s=TAU_EPSILON_MU_S,
    )
    coupled_s_only = analytical_coupled_relative_transfer(
        frequency_hz=1.0,
        near_distance_m=3000.0,
        far_distance_m=6000.0,
        density_kg_m3=density,
        shear_modulus_unrelaxed_pa=mu_u,
        bulk_modulus_unrelaxed_pa=kappa_u,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_mu_s=TAU_EPSILON_MU_S,
        tau_epsilon_kappa_s=TAU_SIGMA_S,
        mode="shear",
    )
    assert coupled_s_only == pytest.approx(pure_s, rel=1.0e-12, abs=1.0e-12)

    # Pure bulk matches analytical_longitudinal_relative_transfer exactly.
    pure_p = analytical_longitudinal_relative_transfer(
        frequency_hz=1.0,
        near_distance_m=5000.0,
        far_distance_m=10000.0,
        density_kg_m3=density,
        shear_modulus_unrelaxed_pa=mu_u,
        bulk_modulus_unrelaxed_pa=kappa_u,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_kappa_s=TAU_EPSILON_MU_S,
    )
    coupled_p_only = analytical_coupled_relative_transfer(
        frequency_hz=1.0,
        near_distance_m=5000.0,
        far_distance_m=10000.0,
        density_kg_m3=density,
        shear_modulus_unrelaxed_pa=mu_u,
        bulk_modulus_unrelaxed_pa=kappa_u,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_mu_s=TAU_SIGMA_S,
        tau_epsilon_kappa_s=TAU_EPSILON_MU_S,
        mode="longitudinal",
    )
    assert coupled_p_only == pytest.approx(pure_p, rel=1.0e-12, abs=1.0e-12)

    # Coupled P attenuation is strictly stronger than bulk-only attenuation.
    coupled_both = analytical_coupled_relative_transfer(
        frequency_hz=1.0,
        near_distance_m=5000.0,
        far_distance_m=10000.0,
        density_kg_m3=density,
        shear_modulus_unrelaxed_pa=mu_u,
        bulk_modulus_unrelaxed_pa=kappa_u,
        tau_sigma_s=TAU_SIGMA_S,
        tau_epsilon_mu_s=TAU_EPSILON_MU_S,
        tau_epsilon_kappa_s=TAU_EPSILON_MU_S,
        mode="longitudinal",
    )
    assert abs(coupled_both) < abs(coupled_p_only) < 1.0


def test_load_receiver_signals_prefers_stations_h5(tmp_path):
    record_dir = tmp_path / "stations_output"
    record_dir.mkdir(parents=True)
    coords = np.array([[3000.0, 0.0, 0.0], [6000.0, 0.0, 0.0]], dtype=np.float64)
    disp = np.zeros((3, 2, 3), dtype=np.float64)
    disp[:, 0, 1] = [0.0, 1.5, 3.0]
    disp[:, 1, 1] = [0.0, -0.5, 2.0]
    with h5py.File(record_dir / "stations.h5", "w") as handle:
        handle.create_dataset("steps", data=np.array([0, 2, 4], dtype=np.int64), compression=None)
        handle.create_dataset(
            "time_s", data=np.array([0.0, 0.01, 0.02], dtype=np.float64), compression=None
        )
        handle.create_dataset(
            "names", data=np.array([b"NEAR", b"FAR"], dtype="S4"), compression=None
        )
        handle.create_dataset("coords", data=coords, compression=None)
        handle.create_dataset("displacement", data=disp, compression=None)

    times_s, signals = load_receiver_signals(
        record_dir, receiver_xyz_m=coords, component=1, solver_dt_s=0.005
    )
    np.testing.assert_allclose(times_s, [0.0, 0.01, 0.02])
    np.testing.assert_allclose(signals, [[0.0, 1.5, 3.0], [0.0, -0.5, 2.0]])
