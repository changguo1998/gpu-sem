"""Model writer — extend model.h5 and write partition_{r}.h5 files."""

import os

import h5py
import numpy as np
import numpy.typing as npt

from preprocess.topology_reader import TopologyData


def write_model(
    model_path: str,
    topology: TopologyData,
    fields: dict[str, npt.NDArray],
    boundary_tag: npt.NDArray[np.int64],
    domain_bounds: dict[str, float],
    partition_result: dict | None = None,
) -> None:
    """Extend model.h5 with field data and write partition files.

    model.h5 is extended (append mode) with:
      /field/cell/coords, /field/cell/dxi_dx, /field/cell/jacobian
      /field/cell/mass, /field/cell/vp, /field/cell/vs
      /field/cell/density, /field/cell/lambda, /field/cell/mu
      /field/cell/damping, /field/cell/is_pml
      /field/surface/boundary_tag

    When partition_result is provided, per-rank partition_{r}.h5 files are
    written to the partitions/ subdirectory with local element field data
    and partition metadata.

    Args:
        model_path: Path to model.h5 (extended in-place).
        topology: Mesh topology (used for partition files).
        fields: Dict with keys: coords, jacobian, dxi_dx, mass, vp, vs,
                density, is_pml, damping.
        boundary_tag: Surface boundary tags [n_surface] int64.
        domain_bounds: Dict with xmin, xmax, ymin, ymax, zmin, zmax.
        partition_result: Optional partition output from partition().
    """
    _extend_model_h5(model_path, fields, boundary_tag, domain_bounds)

    # Write global_cell2global_node to model.h5 after extending
    if partition_result is not None:
        global_cell2global_node = partition_result.get("global_cell2global_node")
        n_global_node = partition_result.get("n_global_node")
        if global_cell2global_node is not None:
            with h5py.File(model_path, "a") as f:
                felem = f["field"].require_group("cell")
                _write_dataset(
                    felem,
                    "global_cell2global_node",
                    global_cell2global_node.ravel().astype(np.int32),
                )
                felem.attrs["n_global_node"] = int(n_global_node)

    if partition_result is not None:
        _write_partition_files(model_path, topology, fields, boundary_tag, partition_result)


def _extend_model_h5(
    model_path: str,
    fields: dict[str, npt.NDArray],
    boundary_tag: npt.NDArray[np.int64],
    domain_bounds: dict[str, float],
) -> None:
    with h5py.File(model_path, "a") as f:
        fld = f.require_group("field")
        felem = fld.require_group("cell")

        _write_dataset(felem, "coords", fields.get("coords"), dtype="float64")
        _write_dataset(felem, "dxi_dx", fields.get("dxi_dx"), dtype="float64")
        _write_dataset(felem, "jacobian", fields.get("jacobian"), dtype="float64")
        _write_dataset(felem, "mass", fields.get("mass"), dtype="float64")
        _write_dataset(felem, "vp", fields.get("vp"), dtype="float64")
        _write_dataset(felem, "vs", fields.get("vs"), dtype="float64")
        _write_dataset(felem, "density", fields.get("density"), dtype="float64")
        _write_dataset(felem, "lambda", fields.get("lambda"), dtype="float64")
        _write_dataset(felem, "mu", fields.get("mu"), dtype="float64")
        _write_dataset(felem, "damping", fields.get("damping"), dtype="float64")

        for key in ("tau_sigma", "tau_epsilon_mu", "tau_epsilon_kappa", "q_mu", "q_kappa"):
            array = fields.get(key)
            if array is not None:
                _write_dataset(felem, key, array, dtype="float64")
        if "tau_sigma" in felem:
            felem["tau_sigma"].attrs["n_sls"] = int(felem["tau_sigma"].shape[-1])
            reference_frequency_hz = fields.get("attenuation_reference_frequency_hz")
            if reference_frequency_hz is not None:
                felem["tau_sigma"].attrs["f0_Hz"] = float(reference_frequency_hz)

        is_pml = fields.get("is_pml", np.array([], dtype=np.bool_))
        _write_dataset(felem, "is_pml", is_pml.astype(np.int8), dtype="int8")

        # Write C-PML per-GLL-node fields and region codes
        for key in (
            "pml_K",
            "pml_d",
            "pml_alpha",
            "pml_coef_alpha",
            "pml_coef_beta",
            "pml_coef_abar",
            "pml_coef_strain",
        ):
            arr = fields.get(key)
            if arr is not None:
                _write_dataset(felem, key, arr, dtype="float64")
        pml_region = fields.get("pml_region")
        if pml_region is not None:
            _write_dataset(felem, "pml_region", pml_region, dtype="int32")

        fsurf = fld.require_group("surface")
        if boundary_tag is not None:
            _write_dataset(fsurf, "boundary_tag", boundary_tag, dtype="int64")

        domain = f.require_group("domain")
        for key in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
            domain.attrs[key] = float(domain_bounds[key])


def _write_partition_files(
    model_path: str,
    topology: TopologyData,
    fields: dict[str, npt.NDArray],
    boundary_tag: npt.NDArray[np.int64],
    partition_result: dict,
) -> None:
    mesh_dir = os.path.dirname(os.path.abspath(model_path))
    parts_dir = os.path.join(mesh_dir, "partitions")
    os.makedirs(parts_dir, exist_ok=True)

    element_to_rank = partition_result.get("element_to_rank")
    n_ranks = partition_result.get("n_ranks", 1)
    per_rank = partition_result.get("per_rank", {})  # dict rank → dict

    if element_to_rank is None:
        element_to_rank = np.zeros(topology.n_cell, dtype=np.int32)

    field_keys = [
        "coords",
        "dxi_dx",
        "jacobian",
        "mass",
        "vp",
        "vs",
        "density",
        "lambda",
        "mu",
        "damping",
    ]

    # C-PML per-GLL-node fields (shape [n_cell, NGLL^3, N])
    cpml_field_keys = [
        "pml_K",
        "pml_d",
        "pml_alpha",
        "pml_coef_alpha",
        "pml_coef_beta",
        "pml_coef_abar",
        "pml_coef_strain",
    ]
    attenuation_field_keys = [
        "tau_sigma",
        "tau_epsilon_mu",
        "tau_epsilon_kappa",
        "q_mu",
        "q_kappa",
    ]

    # Remove stale partition_*.h5 files when n_ranks shrinks.
    if os.path.isdir(parts_dir):
        for entry in os.listdir(parts_dir):
            if entry.startswith("partition_") and entry.endswith(".h5"):
                suffix = entry[len("partition_") : -len(".h5")]
                if suffix.isdigit() and int(suffix) >= n_ranks:
                    os.remove(os.path.join(parts_dir, entry))

    for r in range(n_ranks):
        rk = per_rank.get(r, {})
        local_ids = np.asarray(rk.get("local_cell_ids", []), dtype=np.int64)
        ghost_ids = np.asarray(rk.get("ghost_cell_ids", []), dtype=np.int64)
        ghost_owners = np.asarray(rk.get("ghost_owners", []), dtype=np.int32)

        local_zero = local_ids  # already 0-based from partition.py
        n_local_cell = len(local_zero)

        part_path = os.path.join(parts_dir, f"partition_{r}.h5")
        with h5py.File(part_path, "w") as f:
            fld_grp = f.create_group("field")
            felem_grp = fld_grp.create_group("cell")

            for key in field_keys:
                arr = fields.get(key)
                if arr is None:
                    continue
                local_data = arr[local_zero] if n_local_cell > 0 else np.array([], dtype=arr.dtype)
                _write_dataset(felem_grp, key, local_data)

            # Write C-PML per-GLL-node fields
            for key in cpml_field_keys:
                arr = fields.get(key)
                if arr is None:
                    continue
                local_data = arr[local_zero] if n_local_cell > 0 else np.array([], dtype=arr.dtype)
                _write_dataset(felem_grp, key, local_data)

            for key in attenuation_field_keys:
                arr = fields.get(key)
                if arr is None:
                    continue
                local_data = arr[local_zero] if n_local_cell > 0 else np.array([], dtype=arr.dtype)
                _write_dataset(felem_grp, key, local_data)

            # Write PML region codes (per-element int32) and is_pml flag (int8)
            pml_region = fields.get("pml_region")
            if pml_region is not None:
                local_region = (
                    pml_region[local_zero] if n_local_cell > 0 else np.array([], dtype=np.int32)
                )
                _write_dataset(felem_grp, "pml_region", local_region, dtype="int32")

            is_pml_field = fields.get("is_pml")
            if is_pml_field is not None:
                local_is_pml = (
                    np.asarray(is_pml_field[local_zero], dtype=np.int8)
                    if n_local_cell > 0
                    else np.array([], dtype=np.int8)
                )
                _write_dataset(felem_grp, "is_pml", local_is_pml, dtype="int8")

            # Write local_cell2rank_node and n_rank_node (compact solver ibool)
            local_cell2rank_node_4d = rk.get("local_cell2rank_node")
            if local_cell2rank_node_4d is not None and n_local_cell > 0:
                local_cell2rank_node_local = (
                    local_cell2rank_node_4d[:n_local_cell].ravel().astype(np.int32)
                )
                _write_dataset(
                    felem_grp, "local_cell2rank_node", local_cell2rank_node_local, dtype="int32"
                )
            n_rank_node = rk.get("n_rank_node")
            if n_rank_node is not None:
                felem_grp.attrs["n_rank_node"] = int(n_rank_node)

            # Write local_cell2global_node (sparse global IDs for read_partition_all merge)
            local_cell2global_node_4d = rk.get("local_cell2global_node")
            if local_cell2global_node_4d is not None and n_local_cell > 0:
                local_cell2global_node_local = (
                    local_cell2global_node_4d[:n_local_cell].ravel().astype(np.int32)
                )
                _write_dataset(
                    felem_grp,
                    "local_cell2global_node",
                    local_cell2global_node_local,
                    dtype="int32",
                )

            fsurf_grp = fld_grp.create_group("surface")
            _write_dataset(fsurf_grp, "boundary_tag", boundary_tag, dtype="int64")

            part_grp = f.create_group("partition")
            part_grp.attrs["n_ranks"] = n_ranks
            _write_dataset(part_grp, "element_to_rank", element_to_rank, dtype="int32")
            _write_dataset(part_grp, "local_cell_ids", local_ids, dtype="int64")
            _write_dataset(part_grp, "ghost_cell_ids", ghost_ids, dtype="int64")
            _write_dataset(part_grp, "ghost_owners", ghost_owners, dtype="int32")

            exchange = rk.get("exchange", {})
            if exchange:
                exch_grp = part_grp.create_group("exchange")
                for neighbor, dof_dict in exchange.items():
                    ng = exch_grp.create_group(f"neighbor_{neighbor}")
                    send_arr = np.asarray(dof_dict.get("send_dof", []), dtype=np.int32)
                    recv_arr = np.asarray(dof_dict.get("recv_dof", []), dtype=np.int32)
                    _write_dataset(ng, "send_dof", send_arr, dtype="int32")
                    _write_dataset(ng, "recv_dof", recv_arr, dtype="int32")


def _write_dataset(
    group: h5py.Group, name: str, data: npt.NDArray | None, *, dtype: str | None = None
) -> None:
    if name in group:
        del group[name]
    if data is None or data.size == 0:
        return
    group.create_dataset(name, data=data, dtype=dtype, compression=None)
