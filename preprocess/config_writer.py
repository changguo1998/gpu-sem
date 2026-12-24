"""Config writer — write config.h5."""

import os

import h5py
import numpy as np
import numpy.typing as npt

from preprocess.config_loader import (
    resolve_source_force_vector,
    resolve_station_output,
    resolve_wavefield_output,
)


def write_config(
    config_path: str,
    config_module,
    domain_bounds: dict[str, float],
    stf_t: npt.NDArray[np.float64],
    stf_values: npt.NDArray[np.float64],
    source_xyz: npt.NDArray[np.float64] | None = None,
    source_loc_result: dict | None = None,
    *,
    solver_dt: float | None = None,
    snapshot_stride: int | None = None,
    nsteps: int | None = None,
    recording_map: dict | None = None,
    wavefield_output_cfg: dict | None = None,
    wavefield_stride: int | None = None,
    station_output_cfg: dict | None = None,
    station_stride: int | None = None,
    station_loc_result: dict | None = None,
) -> None:
    """Write config.h5 with simulation, domain, source, and output configuration."""
    if wavefield_output_cfg is None:
        if hasattr(config_module, "wavefield_output") or hasattr(config_module, "output_dt_s"):
            wavefield_output_cfg = resolve_wavefield_output(config_module)
        else:
            wavefield_output_cfg = {
                "enabled": False,
                "fields": [],
                "dt_s": 0.0,
                "precision": str(getattr(config_module, "snapshot_precision", "float32")),
                "include_pml": False,
            }
    if station_output_cfg is None:
        station_output_cfg = resolve_station_output(config_module)

    if solver_dt is None:
        if wavefield_output_cfg["enabled"]:
            solver_dt = float(wavefield_output_cfg["dt_s"])
        elif station_output_cfg["enabled"]:
            solver_dt = float(station_output_cfg["dt_s"])
        else:
            solver_dt = float(getattr(config_module, "output_dt_s", 0.0))
    if snapshot_stride is None:
        snapshot_stride = 1
    if wavefield_stride is None:
        wavefield_stride = int(snapshot_stride) if wavefield_output_cfg["enabled"] else 0
    if station_stride is None:
        station_stride = 1 if station_output_cfg["enabled"] else 0
    if nsteps is None:
        nsteps = int(config_module.nsteps)

    force_vector = np.asarray(resolve_source_force_vector(config_module), dtype=np.float64)

    parent_dir = os.path.dirname(os.path.abspath(config_path))
    os.makedirs(parent_dir, exist_ok=True)

    with h5py.File(config_path, "w") as f:
        _write_simulation(
            f,
            config_module,
            solver_dt,
            snapshot_stride,
            nsteps,
            recording_map=recording_map,
            wavefield_output_cfg=wavefield_output_cfg,
        )
        _write_domain(f, domain_bounds)
        _write_source(f, stf_t, stf_values, source_xyz, source_loc_result, force_vector)
        _write_outputs(
            f,
            wavefield_output_cfg,
            int(wavefield_stride),
            station_output_cfg,
            int(station_stride),
            station_loc_result,
        )


def _write_simulation(
    f: h5py.File,
    config_module,
    solver_dt: float,
    snapshot_stride: int,
    nsteps: int,
    recording_map: dict | None = None,
    wavefield_output_cfg: dict | None = None,
) -> None:
    grp = f.create_group("simulation")
    grp.attrs["title"] = config_module.title

    grp.attrs["polynomial_order"] = int(config_module.polynomial_order)
    grp.attrs["solver_dt"] = solver_dt
    legacy_output_dt = getattr(config_module, "output_dt_s", None)
    if legacy_output_dt is None and wavefield_output_cfg and wavefield_output_cfg["enabled"]:
        legacy_output_dt = wavefield_output_cfg["dt_s"]
    grp.attrs["output_dt_s"] = float(
        legacy_output_dt if legacy_output_dt is not None else solver_dt
    )
    grp.attrs["snapshot_stride"] = snapshot_stride
    grp.attrs["nsteps"] = nsteps
    grp.attrs["cfl_safety"] = float(config_module.cfl_safety)
    legacy_precision = getattr(config_module, "snapshot_precision", None)
    if legacy_precision is None and wavefield_output_cfg is not None:
        legacy_precision = wavefield_output_cfg["precision"]
    grp.attrs["snapshot_precision"] = str(legacy_precision or "float32")
    grp.attrs["storage_limit_gb"] = float(config_module.storage_limit_gb)
    grp.attrs["record_depth_max_m"] = float(config_module.record_depth_max_m)
    # Mesh grid dimensions
    grp.attrs["nx_elements"] = int(getattr(config_module, "nx_elements", 0))
    grp.attrs["ny_elements"] = int(getattr(config_module, "ny_elements", 0))
    grp.attrs["nz_elements"] = int(getattr(config_module, "nz_elements", 0))
    # PML thickness (elements)
    pml = getattr(config_module, "pml_thickness", {})
    grp.attrs["pml_xmin"] = int(pml.get("xmin", 0))
    grp.attrs["pml_xmax"] = int(pml.get("xmax", 0))
    grp.attrs["pml_ymin"] = int(pml.get("ymin", 0))
    grp.attrs["pml_ymax"] = int(pml.get("ymax", 0))
    grp.attrs["pml_zmin"] = int(pml.get("zmin", 0))
    grp.attrs["pml_zmax"] = int(pml.get("zmax", 0))
    grp.attrs["log_stride"] = int(getattr(config_module, "log_stride", 1))
    grp.attrs["restart_dt_s"] = float(getattr(config_module, "restart_dt_s", 0.0))

    # Tile sizes (element counts)
    tilex = getattr(config_module, "tilex_elements", [])
    tiley = getattr(config_module, "tiley_elements", [])

    if tilex:
        grp.create_dataset(
            "tilex_elements", data=np.array(tilex, dtype=np.int64), compression=None
        )
    if tiley:
        grp.create_dataset(
            "tiley_elements", data=np.array(tiley, dtype=np.int64), compression=None
        )
    if recording_map is not None:
        grp.attrs["record_depth_actual_m"] = recording_map.get(
            "record_depth_actual_m", float(config_module.record_depth_max_m)
        )


def _write_domain(f: h5py.File, domain_bounds: dict[str, float]) -> None:
    grp = f.create_group("domain")
    for key in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        grp.attrs[key] = float(domain_bounds[key])


def _write_source(
    f: h5py.File,
    stf_t: npt.NDArray[np.float64],
    stf_values: npt.NDArray[np.float64],
    source_xyz: npt.NDArray[np.float64] | None,
    source_loc_result: dict | None = None,
    force_vector: npt.NDArray[np.float64] | None = None,
) -> None:
    grp = f.create_group("source")

    grp.create_dataset("stf_t", data=stf_t, dtype="float64", compression=None)
    grp.create_dataset("stf_values", data=stf_values, dtype="float64", compression=None)
    if force_vector is not None:
        grp.create_dataset("force_vector", data=force_vector, dtype="float64", compression=None)

    if source_xyz is not None:
        grp.attrs["x"] = float(source_xyz[0])
        grp.attrs["y"] = float(source_xyz[1])
        grp.attrs["z"] = float(source_xyz[2])

    # Write precomputed source element list + Lagrange weights
    if source_loc_result is not None:
        n_src = source_loc_result.get("n_src_cell", 0)
        grp.attrs["n_src_cell"] = n_src
        if n_src > 0:
            src_grp = grp.create_group("cells")
            src_grp.create_dataset(
                "cell_ids", data=source_loc_result["cell_ids"], dtype="int64", compression=None
            )
            src_grp.create_dataset(
                "xi", data=source_loc_result["xi"], dtype="float64", compression=None
            )
            src_grp.create_dataset(
                "eta", data=source_loc_result["eta"], dtype="float64", compression=None
            )
            src_grp.create_dataset(
                "zeta", data=source_loc_result["zeta"], dtype="float64", compression=None
            )
            src_grp.create_dataset(
                "weights", data=source_loc_result["weights"], dtype="float64", compression=None
            )


def _write_outputs(
    f: h5py.File,
    wavefield_output_cfg: dict,
    wavefield_stride: int,
    station_output_cfg: dict,
    station_stride: int,
    station_loc_result: dict | None,
) -> None:
    out_grp = f.create_group("output")

    wf_grp = out_grp.create_group("wavefield")
    wf_enabled = bool(wavefield_output_cfg.get("enabled", False))
    wf_grp.attrs["enabled"] = int(wf_enabled)
    wf_grp.attrs["dt_s"] = float(wavefield_output_cfg.get("dt_s", 0.0)) if wf_enabled else 0.0
    wf_grp.attrs["stride"] = int(wavefield_stride) if wf_enabled else 0
    wf_grp.attrs["precision"] = str(wavefield_output_cfg.get("precision", "float32"))
    wf_grp.attrs["include_pml"] = int(bool(wavefield_output_cfg.get("include_pml", False)))
    wf_grp.attrs["fields"] = ",".join(wavefield_output_cfg.get("fields", [])) if wf_enabled else ""

    st_grp = out_grp.create_group("stations")
    st_enabled = bool(station_output_cfg.get("enabled", False))
    st_grp.attrs["enabled"] = int(st_enabled)
    st_grp.attrs["dt_s"] = float(station_output_cfg.get("dt_s", 0.0)) if st_enabled else 0.0
    st_grp.attrs["stride"] = int(station_stride) if st_enabled else 0
    st_grp.attrs["precision"] = str(station_output_cfg.get("precision", "float32"))
    st_grp.attrs["fields"] = ",".join(station_output_cfg.get("fields", [])) if st_enabled else ""
    if not st_enabled or station_loc_result is None or int(station_loc_result["n_stations"]) == 0:
        st_grp.attrs["n_stations"] = 0
        st_grp.attrs["n_strain_entries"] = 0
        return

    names = [str(name) for name in station_loc_result["names"]]
    max_len = max(1, max(len(name.encode("ascii")) for name in names))
    encoded_names = np.asarray([name.encode("ascii") for name in names], dtype=f"S{max_len}")
    st_grp.attrs["n_stations"] = int(station_loc_result["n_stations"])
    st_grp.attrs["n_strain_entries"] = int(station_loc_result["n_strain_entries"])
    st_grp.create_dataset("names", data=encoded_names, compression=None)
    for dataset_name in (
        "coords",
        "allow_pml",
        "canonical_cell_ids",
        "canonical_xi",
        "canonical_weights",
        "strain_station_index",
        "strain_cell_ids",
        "strain_xi",
        "strain_grad_weights",
        "strain_cell_centroids",
        "strain_vp_m_s",
        "strain_vs_m_s",
        "strain_density_kg_m3",
    ):
        st_grp.create_dataset(
            dataset_name, data=station_loc_result[dataset_name], compression=None
        )
