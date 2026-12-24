import os
import sys
import tempfile

import h5py
import numpy as np

_project_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, _project_root)

from preprocess.config_writer import write_config


def _make_mock_config():
    """Create a mock config module with new field names and unit suffixes."""
    from types import ModuleType

    mod = ModuleType("mock_config")
    mod.title = "test_simulation"
    mod.polynomial_order = 3
    mod.output_dt_s = 0.001
    mod.nsteps = 100
    mod.cfl_safety = 0.5
    mod.snapshot_precision = "float32"
    mod.storage_limit_gb = 100.0
    mod.record_depth_max_m = 500.0
    mod.nx_elements = 16
    mod.ny_elements = 16
    mod.nz_elements = 8
    mod.pml_thickness = {"xmin": 3, "xmax": 3, "ymin": 3, "ymax": 3, "zmin": 0, "zmax": 3}
    mod.tilex_elements = [5, 5]
    mod.tiley_elements = [5, 5]
    return mod


class TestConfigWriter:
    def test_writes_simulation_group(self):
        config = _make_mock_config()
        domain_bounds = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 2}
        stf_t = np.arange(100, dtype=np.float64) * 0.001
        stf_values = np.sin(stf_t * 2 * np.pi * 5, dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "configs", "config.h5")
            write_config(config_path, config, domain_bounds, stf_t, stf_values)

            with h5py.File(config_path, "r") as f:
                assert "simulation" in f
                sim = f["simulation"]
                assert sim.attrs["title"] == "test_simulation"
                assert sim.attrs["polynomial_order"] == 3
                # solver_dt falls back to config_module.output_dt_s
                assert sim.attrs["solver_dt"] == 0.001
                assert sim.attrs["output_dt_s"] == 0.001
                # snapshot_stride defaults to 1 when not passed
                assert sim.attrs["snapshot_stride"] == 1
                assert sim.attrs["nsteps"] == 100
                assert sim.attrs["cfl_safety"] == 0.5
                assert sim.attrs["snapshot_precision"] == "float32"
                assert sim.attrs["storage_limit_gb"] == 100.0
                # New element-based tile fields
                assert sim.attrs["nx_elements"] == 16
                assert sim.attrs["ny_elements"] == 16
                assert sim.attrs["nz_elements"] == 8
                assert sim.attrs["pml_xmin"] == 3
                assert sim.attrs["pml_xmax"] == 3
                assert sim.attrs["pml_ymin"] == 3
                assert sim.attrs["pml_ymax"] == 3
                assert sim.attrs["pml_zmin"] == 0
                assert sim.attrs["pml_zmax"] == 3
                assert list(sim["tilex_elements"][:]) == [5, 5]
                assert list(sim["tiley_elements"][:]) == [5, 5]

    def test_writes_domain_group(self):
        config = _make_mock_config()
        domain_bounds = {
            "xmin": -1.0,
            "xmax": 2.0,
            "ymin": -0.5,
            "ymax": 1.5,
            "zmin": 0.0,
            "zmax": 3.0,
        }
        stf_t = np.arange(100, dtype=np.float64) * 0.001
        stf_values = np.sin(stf_t)

        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "configs", "config.h5")
            write_config(config_path, config, domain_bounds, stf_t, stf_values)

            with h5py.File(config_path, "r") as f:
                assert "domain" in f
                dom = f["domain"]
                for key, val in domain_bounds.items():
                    assert dom.attrs[key] == val, f"{key}: {dom.attrs[key]} != {val}"

    def test_writes_source_group(self):
        config = _make_mock_config()
        domain_bounds = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 2}
        stf_t = np.arange(100, dtype=np.float64) * 0.001
        stf_values = np.sin(stf_t * 2 * np.pi * 5, dtype=np.float64)
        source_xyz = np.array([500.0, 500.0, 0.0], dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "configs", "config.h5")
            write_config(config_path, config, domain_bounds, stf_t, stf_values, source_xyz)

            with h5py.File(config_path, "r") as f:
                assert "source" in f
                src = f["source"]
                assert np.array_equal(src["stf_t"][:], stf_t)
                assert np.array_equal(src["stf_values"][:], stf_values)
                assert src.attrs["x"] == 500.0
                assert src.attrs["y"] == 500.0
                assert src.attrs["z"] == 0.0

    def test_source_without_xyz(self):
        config = _make_mock_config()
        domain_bounds = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 2}
        stf_t = np.arange(100, dtype=np.float64) * 0.001
        stf_values = np.sin(stf_t)

        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "configs", "config.h5")
            write_config(config_path, config, domain_bounds, stf_t, stf_values, source_xyz=None)

            with h5py.File(config_path, "r") as f:
                assert "source" in f
                assert "x" not in f["source"].attrs

    def test_create_parent_dirs(self):
        config = _make_mock_config()
        domain_bounds = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 2}
        stf_t = np.array([0.0, 0.001], dtype=np.float64)
        stf_values = np.array([0.0, 0.1], dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "deeply", "nested", "config.h5")
            write_config(config_path, config, domain_bounds, stf_t, stf_values)
            assert os.path.isfile(config_path)

    def test_stf_values_are_float64(self):
        config = _make_mock_config()
        domain_bounds = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 2}
        stf_t = np.arange(100, dtype=np.float64)
        stf_values = np.arange(100, dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "configs", "config.h5")
            write_config(config_path, config, domain_bounds, stf_t, stf_values)

            with h5py.File(config_path, "r") as f:
                assert f["source"]["stf_t"].dtype == np.float64
                assert f["source"]["stf_values"].dtype == np.float64

    def test_writes_force_vector_and_output_groups(self):
        config = _make_mock_config()
        config.source_force_vector = [0.6, 0.3, 0.7]
        domain_bounds = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 2}
        stf_t = np.array([0.0, 0.001], dtype=np.float64)
        stf_values = np.array([0.0, 1.0], dtype=np.float64)
        wf_cfg = {
            "enabled": True,
            "fields": ["displacement", "strain"],
            "dt_s": 0.002,
            "precision": "float32",
            "include_pml": True,
        }
        st_cfg = {
            "enabled": False,
            "fields": [],
            "dt_s": 0.0,
            "precision": "float32",
            "stations": [],
        }
        with tempfile.TemporaryDirectory() as td:
            config_path = os.path.join(td, "config.h5")
            write_config(
                config_path,
                config,
                domain_bounds,
                stf_t,
                stf_values,
                wavefield_output_cfg=wf_cfg,
                wavefield_stride=2,
                station_output_cfg=st_cfg,
                station_stride=0,
            )
            with h5py.File(config_path, "r") as f:
                np.testing.assert_allclose(f["source/force_vector"][:], [0.6, 0.3, 0.7])
                assert f["source/force_vector"].compression is None
                wf = f["output/wavefield"]
                assert int(wf.attrs["enabled"]) == 1
                assert int(wf.attrs["stride"]) == 2
                assert int(wf.attrs["include_pml"]) == 1
                assert wf.attrs["precision"] == "float32"
                assert wf.attrs["fields"] == "displacement,strain"
                assert int(f["output/stations"].attrs["enabled"]) == 0
