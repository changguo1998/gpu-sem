"""Shared read-only helpers for Stage 2 SEM wavefield and station outputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

_STATION_FIELDS = (
    "displacement",
    "velocity",
    "acceleration",
    "strain",
    "stress",
    "rotation",
    "divergence",
    "pressure",
)
_WAVEFIELD_MAP_RE = re.compile(r"wavefield_map_(\d+)\.h5")
_RECORD_FILE_RE = re.compile(r"record_(\d+)_(\d+)\.h5")


def read_source_info(config_h5: Path | str) -> dict[str, Any]:
    """Read source position, force vector, STF, and timing metadata from config.h5."""
    config_path = Path(config_h5)
    with h5py.File(config_path, "r") as config_file:
        source_group = config_file["source"]
        source_attrs = source_group.attrs
        source_xyz_m = np.array(
            [float(source_attrs["x"]), float(source_attrs["y"]), float(source_attrs["z"])],
            dtype=np.float64,
        )
        if "force_vector" in source_group:
            force_vector = np.asarray(source_group["force_vector"], dtype=np.float64).reshape(3)
        else:
            force_vector = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        stf_time_s = np.asarray(source_group["stf_t"], dtype=np.float64)
        stf_values = np.asarray(source_group["stf_values"], dtype=np.float64)

        sim_attrs = config_file["simulation"].attrs
        solver_dt_s = float(sim_attrs["solver_dt"])
        snapshot_stride = int(sim_attrs.get("snapshot_stride", 1))
        nsteps = int(sim_attrs["nsteps"])

        wavefield_stride = snapshot_stride
        station_stride = 0
        if "output" in config_file:
            output_group = config_file["output"]
            if "wavefield" in output_group:
                wf_attrs = output_group["wavefield"].attrs
                if int(wf_attrs.get("enabled", 0)):
                    wavefield_stride = int(wf_attrs.get("stride", snapshot_stride))
                else:
                    wavefield_stride = 0
            if "stations" in output_group:
                st_attrs = output_group["stations"].attrs
                if int(st_attrs.get("enabled", 0)):
                    station_stride = int(st_attrs.get("stride", 0))

    return {
        "source_xyz_m": source_xyz_m,
        "force_vector": force_vector,
        "stf_time_s": stf_time_s,
        "stf_values": stf_values,
        "solver_dt_s": solver_dt_s,
        "snapshot_stride": snapshot_stride,
        "wavefield_stride": wavefield_stride,
        "station_stride": station_stride,
        "nsteps": nsteps,
    }


def project_green_tensor(
    green_tensor: npt.ArrayLike, force_vector: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Project a (..., 3, 3) Green tensor onto an unnormalized (3,) force vector."""
    tensor = np.asarray(green_tensor, dtype=np.float64)
    force = np.asarray(force_vector, dtype=np.float64).reshape(3)
    return np.einsum("...ij,j->...i", tensor, force)


def _decode_ascii_names(raw_names: np.ndarray) -> list[str]:
    names: list[str] = []
    for entry in raw_names:
        if isinstance(entry, bytes):
            names.append(entry.decode("ascii").rstrip("\x00"))
        elif isinstance(entry, np.bytes_):
            names.append(bytes(entry).decode("ascii").rstrip("\x00"))
        else:
            names.append(str(entry))
    return names


def load_station_output(output_dir: Path | str) -> dict[str, Any]:
    """Load merged station traces from <output_dir>/stations.h5."""
    output_path = Path(output_dir)
    station_path = output_path if output_path.is_file() else output_path / "stations.h5"
    if not station_path.is_file():
        raise FileNotFoundError(f"stations.h5 not found: {station_path}")

    data: dict[str, Any] = {}
    with h5py.File(station_path, "r") as station_file:
        data["steps"] = np.asarray(station_file["steps"], dtype=np.int64)
        data["time_s"] = np.asarray(station_file["time_s"], dtype=np.float64)
        data["names"] = _decode_ascii_names(np.asarray(station_file["names"]))
        data["coords"] = np.asarray(station_file["coords"], dtype=np.float64)
        for field_name in _STATION_FIELDS:
            if field_name in station_file:
                data[field_name] = np.asarray(station_file[field_name])
        for key in station_file.keys():
            if key.startswith("strain_"):
                data[key] = np.asarray(station_file[key])
    return data


def find_station_index(
    station_data: dict[str, Any], target_xyz_m: npt.ArrayLike, tolerance_m: float = 1.0
) -> int:
    """Return index of the nearest station to target_xyz_m within tolerance_m."""
    coords = np.asarray(station_data["coords"], dtype=np.float64)
    target = np.asarray(target_xyz_m, dtype=np.float64).reshape(3)
    if coords.size == 0:
        raise ValueError("station output contains no stations")
    distances = np.linalg.norm(coords - target[None, :], axis=1)
    nearest_index = int(np.argmin(distances))
    nearest_distance = float(distances[nearest_index])
    if nearest_distance > tolerance_m:
        raise ValueError(
            f"target {target} is {nearest_distance:.3f} m from nearest station "
            f"{coords[nearest_index]}; tolerance is {tolerance_m:.3f} m"
        )
    return nearest_index


def resolve_partitions_dir(output_dir: Path, partitions_dir: Path | str | None = None) -> Path:
    """Resolve partitions/ directory adjacent to output_dir."""
    if partitions_dir is not None:
        resolved = Path(partitions_dir)
        if not resolved.is_dir():
            raise FileNotFoundError(f"partitions directory not found: {resolved}")
        return resolved
    for candidate in (output_dir.parent / "partitions", output_dir.parents[1] / "partitions"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate partitions/ directory relative to {output_dir}")


def _load_rank_coords(
    map_path: Path, part_dir: Path
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], tuple[int, int, int, int]]:
    """Return (deduplicated node_coords, flat cell_coords, cell_shape) for one wavefield map."""
    with h5py.File(map_path, "r") as map_file:
        n_output_cell = int(map_file.attrs["n_output_cell"])
        n_output_node = int(map_file.attrs["n_output_node"])
        partition_start = int(map_file.attrs["source_partition_start"])
        partition_count = int(map_file.attrs["source_partition_count"])
        if n_output_cell == 0:
            empty = np.empty((0, 3), dtype=np.float64)
            return empty, empty, (0, 0, 0, 0)
        output_cell_local = np.asarray(map_file["output_cell_local"], dtype=np.int64)
        cell2output_node = np.asarray(map_file["output_cell2output_node"], dtype=np.int64).ravel()

    coord_chunks = []
    for partition_index in range(partition_start, partition_start + partition_count):
        partition_path = part_dir / f"partition_{partition_index}.h5"
        with h5py.File(partition_path, "r") as partition_file:
            coord_chunks.append(np.asarray(partition_file["field/cell/coords"], dtype=np.float64))
    merged_coords = np.concatenate(coord_chunks, axis=0)
    selected_coords = merged_coords[output_cell_local]
    cell_shape = tuple(int(dim) for dim in selected_coords.shape[:-1])
    flat_cell_coords = selected_coords.reshape(-1, 3)
    node_coords = np.empty((n_output_node, 3), dtype=np.float64)
    node_coords[cell2output_node] = flat_cell_coords
    return node_coords, flat_cell_coords, cell_shape


def load_wavefield_index(
    output_dir: Path | str, partitions_dir: Path | str | None = None
) -> dict[str, Any]:
    """Build a lightweight coordinate and record-file index without loading field arrays."""
    out_path = Path(output_dir).resolve()
    if not out_path.is_dir():
        raise FileNotFoundError(f"wavefield output directory not found: {out_path}")
    part_dir = resolve_partitions_dir(out_path, partitions_dir)

    map_by_rank: dict[int, Path] = {}
    for entry in sorted(out_path.iterdir()):
        match = _WAVEFIELD_MAP_RE.fullmatch(entry.name)
        if match is not None:
            map_by_rank[int(match.group(1))] = entry
    if not map_by_rank:
        raise FileNotFoundError(f"No wavefield_map_*.h5 found in {out_path}")

    records_by_step: dict[int, dict[int, Path]] = {}
    for entry in sorted(out_path.iterdir()):
        match = _RECORD_FILE_RE.fullmatch(entry.name)
        if match is not None:
            rank = int(match.group(1))
            step = int(match.group(2))
            records_by_step.setdefault(step, {})[rank] = entry
    if not records_by_step:
        raise FileNotFoundError(f"No record_<rank>_<step>.h5 found in {out_path}")

    steps = sorted(records_by_step)
    all_node_coords: list[npt.NDArray[np.float64]] = []
    all_cell_coords: list[npt.NDArray[np.float64]] = []
    node_rank_ranges: list[dict[str, Any]] = []
    cell_rank_ranges: list[dict[str, Any]] = []
    node_offset = 0
    cell_offset = 0
    for rank in sorted(map_by_rank):
        node_coords, flat_cell_coords, cell_shape = _load_rank_coords(map_by_rank[rank], part_dir)
        if flat_cell_coords.shape[0] == 0:
            continue
        all_node_coords.append(node_coords)
        all_cell_coords.append(flat_cell_coords)
        n_node_rank = int(node_coords.shape[0])
        n_cell_flat = int(flat_cell_coords.shape[0])
        node_rank_ranges.append(
            {
                "rank": rank,
                "start": node_offset,
                "stop": node_offset + n_node_rank,
                "coords": node_coords,
            }
        )
        cell_rank_ranges.append(
            {
                "rank": rank,
                "start": cell_offset,
                "stop": cell_offset + n_cell_flat,
                "coords": flat_cell_coords,
                "cell_shape": cell_shape,
            }
        )
        node_offset += n_node_rank
        cell_offset += n_cell_flat

    if not cell_rank_ranges:
        raise ValueError(f"All wavefield maps in {out_path} have zero output cells")

    times_s: list[float] = []
    field_dtypes: dict[str, np.dtype] = {}
    field_components: dict[str, int] = {}
    field_layouts: dict[str, str] = {}
    for step in steps:
        first_path = next(iter(records_by_step[step].values()))
        with h5py.File(first_path, "r") as record_file:
            times_s.append(float(record_file.attrs["time_s"]))
            if not field_dtypes:
                for key in record_file.keys():
                    if isinstance(record_file[key], h5py.Dataset):
                        dset = record_file[key]
                        field_dtypes[key] = dset.dtype
                        field_components[key] = int(dset.shape[-1])
                        field_layouts[key] = "nodal" if dset.ndim == 3 else "element"

    time_array = np.asarray(times_s, dtype=np.float64)
    dt_s = float(time_array[1] - time_array[0]) if len(time_array) > 1 else 0.0
    return {
        "output_dir": out_path,
        "partitions_dir": part_dir,
        "coords": np.concatenate(all_node_coords, axis=0),
        "element_coords": np.concatenate(all_cell_coords, axis=0),
        "node_rank_ranges": node_rank_ranges,
        "cell_rank_ranges": cell_rank_ranges,
        "rank_ranges": node_rank_ranges,
        "records_by_step": records_by_step,
        "steps": np.asarray(steps, dtype=np.int64),
        "time_s": time_array,
        "dt_s": dt_s,
        "n_steps": len(steps),
        "field_dtypes": field_dtypes,
        "field_components": field_components,
        "field_layouts": field_layouts,
        "displacement_dtype": field_dtypes.get("displacement", np.dtype(np.float32)),
    }


def load_wavefield_subset(
    wavefield_index: dict[str, Any],
    sample_indices: list[int] | npt.ArrayLike,
    field: str = "displacement",
) -> npt.NDArray[Any]:
    """Read selected indices for a single field across all recorded steps."""
    if field not in wavefield_index["field_dtypes"]:
        raise KeyError(
            f"field {field!r} not present in {wavefield_index['output_dir']} "
            f"(available: {sorted(wavefield_index['field_dtypes'])})"
        )
    layout = wavefield_index["field_layouts"][field]
    is_nodal = layout == "nodal"
    rank_ranges = (
        wavefield_index["node_rank_ranges"] if is_nodal else wavefield_index["cell_rank_ranges"]
    )
    coords = wavefield_index["coords"] if is_nodal else wavefield_index["element_coords"]

    indices = np.asarray(sample_indices, dtype=np.int64)
    n_steps = int(wavefield_index["n_steps"])
    n_comp = int(wavefield_index["field_components"][field])
    dtype = wavefield_index["field_dtypes"][field]
    if indices.size == 0:
        return np.empty((n_steps, 0, n_comp), dtype=dtype)
    n_total = int(coords.shape[0])
    if indices.min() < 0 or indices.max() >= n_total:
        raise IndexError(f"sample {layout} index outside merged wavefield coordinates")

    sampled = np.empty((n_steps, indices.size, n_comp), dtype=dtype)
    steps = wavefield_index["steps"]
    records_by_step = wavefield_index["records_by_step"]
    for entry in rank_ranges:
        rank = int(entry["rank"])
        start = int(entry["start"])
        stop = int(entry["stop"])
        positions = np.flatnonzero((indices >= start) & (indices < stop))
        if positions.size == 0:
            continue
        local_indices = indices[positions] - start
        unique_local, inverse = np.unique(local_indices, return_inverse=True)
        for step_index, step in enumerate(steps):
            record_path = records_by_step[int(step)].get(rank)
            if record_path is None:
                raise FileNotFoundError(
                    f"missing record_{rank}_{int(step)}.h5 in {wavefield_index['output_dir']}"
                )
            with h5py.File(record_path, "r") as record_file:
                raw = np.asarray(record_file[field][0]).reshape(-1, n_comp)
            sampled[step_index, positions, :] = raw[unique_local][inverse]
    return sampled


def load_wavefield_at_points(
    output_dir: Path | str,
    points_xyz_m: npt.ArrayLike,
    *,
    field: str = "displacement",
    partitions_dir: Path | str | None = None,
    max_distance_m: float = 1.0e-6,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Extract traces at exact GLL node locations, averaging duplicate shared nodes."""
    wavefield_index = load_wavefield_index(output_dir, partitions_dir)
    if field not in wavefield_index["field_dtypes"]:
        raise KeyError(
            f"field {field!r} not present in {wavefield_index['output_dir']} "
            f"(available: {sorted(wavefield_index['field_dtypes'])})"
        )
    all_coords = (
        wavefield_index["coords"]
        if wavefield_index["field_layouts"][field] == "nodal"
        else wavefield_index["element_coords"]
    )
    requested = np.asarray(points_xyz_m, dtype=np.float64)
    if requested.ndim == 1:
        requested = requested.reshape(1, 3)

    actual_coords = np.empty_like(requested)
    match_indices_by_point: list[np.ndarray] = []
    for point_index, target in enumerate(requested):
        distances = np.linalg.norm(all_coords - target[None, :], axis=1)
        nearest_distance = float(np.min(distances))
        if nearest_distance > max_distance_m:
            raise ValueError(
                f"point {target.tolist()} is not a recorded GLL node; "
                f"nearest distance={nearest_distance:.6g} m"
            )
        nearest_coord = all_coords[int(np.argmin(distances))]
        actual_coords[point_index] = nearest_coord
        matches = np.flatnonzero(
            np.all(np.isclose(all_coords, nearest_coord[None, :], atol=1.0e-6), axis=1)
        )
        match_indices_by_point.append(matches)

    flat_unique = np.unique(np.concatenate(match_indices_by_point))
    lookup = {int(idx): pos for pos, idx in enumerate(flat_unique)}
    subset = np.asarray(
        load_wavefield_subset(wavefield_index, flat_unique, field=field), dtype=np.float64
    )

    n_steps = int(wavefield_index["n_steps"])
    n_comp = int(wavefield_index["field_components"][field])
    values = np.empty((n_steps, len(requested), n_comp), dtype=np.float64)
    for point_index, matches in enumerate(match_indices_by_point):
        positions = [lookup[int(idx)] for idx in matches]
        values[:, point_index, :] = np.mean(subset[:, positions, :], axis=1)
    return wavefield_index["steps"], actual_coords, values
