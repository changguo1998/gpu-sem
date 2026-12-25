"""Regression tests for the full-space analytical comparison."""

import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "examples" / "_shared" / "analytical_compare.py"
SPEC = importlib.util.spec_from_file_location("analytical_compare", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
ANALYTICAL_COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYTICAL_COMPARE)


def test_amplitude_scale_rejects_threefold_postprocess_error():
    assert ANALYTICAL_COMPARE.amplitude_scale_is_acceptable(1.0)
    assert not ANALYTICAL_COMPARE.amplitude_scale_is_acceptable(1.0 / 3.0)


def test_best_fit_scale_uses_sem_over_analytical_convention():
    analytical = np.array([1.0, -2.0, 3.0])
    sem = 1.1 * analytical
    assert np.isclose(ANALYTICAL_COMPARE.best_fit_scale(sem, analytical), 1.1)


def test_scale_fitted_l2_is_invariant_to_sem_amplitude():
    analytical = np.array([1.0, -2.0, 3.0, -1.0])
    sem = np.array([1.0, -1.8, 3.2, -0.9])
    _, original_error = ANALYTICAL_COMPARE.scale_fitted_relative_l2(sem, analytical)
    _, scaled_error = ANALYTICAL_COMPARE.scale_fitted_relative_l2(3.0 * sem, analytical)
    assert np.isclose(original_error, scaled_error)


def test_fixed_receivers_does_not_skip_following_option(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["analytical_compare.py", "output", "--fixed-receivers", "points.npy", "--fullspace"],
    )
    args = ANALYTICAL_COMPARE.parse_args()
    assert args["output_dir"] == "output"
    assert args["fixed_receivers"] == "points.npy"
    assert args["fullspace"] is True


def _write_synthetic_wavefield(tmp_path: Path, *, include_displacement: bool = True):
    part_dir = tmp_path / "partitions"
    out_dir = tmp_path / "output"
    part_dir.mkdir()
    out_dir.mkdir()
    expected = []
    for rank in range(2):
        coords = np.full((1, 1, 1, 2, 3), float(rank), dtype=np.float64)
        with h5py.File(part_dir / f"partition_{rank}.h5", "w") as part:
            part.create_group("field/cell").create_dataset("coords", data=coords, compression=None)
        with h5py.File(out_dir / f"wavefield_map_{rank}.h5", "w") as wmap:
            wmap.attrs.update(
                n_output_cell=1,
                n_output_node=2,
                source_partition_start=rank,
                source_partition_count=1,
            )
            wmap.create_dataset(
                "output_cell_local", data=np.array([0], dtype=np.int32), compression=None
            )
            wmap.create_dataset(
                "output_node_rank", data=np.array([0, 1], dtype=np.int32), compression=None
            )
            wmap.create_dataset(
                "output_node_global_ids",
                data=np.array([rank * 2, rank * 2 + 1], dtype=np.int64),
                compression=None,
            )
            wmap.create_dataset(
                "output_cell2output_node",
                data=np.array([[0, 1]], dtype=np.int32),
                compression=None,
            )
        disp = np.arange(3 * 2 * 3, dtype=np.float32).reshape(3, 2, 3) + rank * 1000
        expected.append(disp)
        for step in range(3):
            with h5py.File(out_dir / f"record_{rank}_{step}.h5", "w") as rec:
                rec.attrs["time_s"] = step * 0.1
                if include_displacement:
                    rec.create_dataset(
                        "displacement", data=disp[step].reshape(1, 2, 3), compression=None
                    )
                else:
                    rec.create_dataset(
                        "strain", data=np.zeros((1, 1, 2, 6), dtype=np.float64), compression=None
                    )
    return out_dir, expected


def test_load_sem_wavefield_reads_only_selected_displacement_traces(tmp_path):
    out_dir, expected = _write_synthetic_wavefield(tmp_path, include_displacement=True)
    sem = ANALYTICAL_COMPARE.load_sem_wavefield(str(out_dir))
    sampled = ANALYTICAL_COMPARE.load_sampled_displacement(sem, [0, 0, 3])

    assert "displacement" not in sem
    assert sampled.shape == (3, 3, 3)
    np.testing.assert_array_equal(sampled[:, 0], expected[0][:, 0])
    np.testing.assert_array_equal(sampled[:, 1], expected[0][:, 0])
    np.testing.assert_array_equal(sampled[:, 2], expected[1][:, 1])


def test_load_sem_wavefield_rejects_strain_only_output(tmp_path):
    out_dir, _ = _write_synthetic_wavefield(tmp_path, include_displacement=False)
    sem = ANALYTICAL_COMPARE.load_sem_wavefield(str(out_dir))

    assert sem["n_steps"] == 3
    with pytest.raises(ValueError, match="displacement dataset is required"):
        ANALYTICAL_COMPARE.load_sampled_displacement(sem, [0])


def test_nearest_node_indices_preserve_fixed_receiver_count():
    coordinates = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    receivers = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])

    indices = ANALYTICAL_COMPARE._nearest_node_indices(coordinates, receivers)

    assert indices == [0, 0]


def test_load_sem_parameters_reads_canonical_cell_material_and_force_vector(tmp_path):
    config_path = tmp_path / "config.h5"
    model_path = tmp_path / "model.h5"
    with h5py.File(config_path, "w") as config:
        source = config.create_group("source")
        source.attrs.update({"x": 1.0, "y": 2.0, "z": 3.0})
        source.create_dataset("stf_t", data=[0.0, 0.1], compression=None)
        source.create_dataset("stf_values", data=[4.0, 5.0], compression=None)
        source.create_dataset("force_vector", data=[0.6, 0.3, 0.7], compression=None)
        simulation = config.create_group("simulation")
        simulation.attrs.update({"output_dt_s": 0.1, "nsteps": 2})
    with h5py.File(model_path, "w") as model:
        cell = model.create_group("field/cell")
        cell.create_dataset("vp", data=[5000.0], compression=None)
        cell.create_dataset("vs", data=[3000.0], compression=None)
        cell.create_dataset("density", data=[2700.0], compression=None)

    parameters = ANALYTICAL_COMPARE.load_sem_parameters(
        str(config_path), str(model_path), n_steps=2
    )

    assert parameters["vp_m_s"] == 5000.0
    assert parameters["vs_m_s"] == 3000.0
    assert parameters["density_kg_m3"] == 2700.0
    np.testing.assert_allclose(parameters["force_vector"], [0.6, 0.3, 0.7])


def test_load_sem_parameters_downsamples_solver_stf_to_output_frames(tmp_path):
    config_path = tmp_path / "config.h5"
    model_path = tmp_path / "model.h5"
    with h5py.File(config_path, "w") as config:
        source = config.create_group("source")
        source.attrs.update({"x": 1.0, "y": 2.0, "z": 3.0})
        source.create_dataset("stf_t", data=np.arange(6) * 0.01, compression=None)
        source.create_dataset("stf_values", data=np.arange(6), compression=None)
        simulation = config.create_group("simulation")
        simulation.attrs.update(
            {"solver_dt": 0.01, "snapshot_stride": 2, "output_dt_s": 0.02, "nsteps": 5}
        )
    with h5py.File(model_path, "w") as model:
        cell = model.create_group("field/cell")
        cell.create_dataset("vp", data=[5000.0], compression=None)
        cell.create_dataset("vs", data=[3000.0], compression=None)
        cell.create_dataset("density", data=[2700.0], compression=None)

    parameters = ANALYTICAL_COMPARE.load_sem_parameters(str(config_path), str(model_path), 3)

    np.testing.assert_array_equal(parameters["output_stf_values"], [0, 2, 4])
    np.testing.assert_array_equal(parameters["stf_values"], [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(parameters["stf_time"], np.arange(6) * 0.01)
    assert parameters["output_dt_s"] == 0.02
