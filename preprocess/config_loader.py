"""Config loader — import config.py via importlib, validate required fields."""

import importlib
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

VALID_OUTPUT_FIELDS = ("displacement", "velocity", "acceleration", "strain")
_WAVEFIELD_OUTPUT_KEYS = {"enabled", "fields", "dt_s", "precision", "include_pml"}
_STATION_OUTPUT_KEYS = {"enabled", "fields", "dt_s", "precision", "stations"}
_STATION_ITEM_KEYS = {"name", "x_m", "y_m", "z_m", "allow_pml"}

REQUIRED_KEYS = {
    "title": (str,),
    "polynomial_order": (int,),
    "total_duration_s": (int, float),
    "cfl_safety": (int, float),
    "storage_limit_gb": (int, float),
    "n_ranks": (int,),
    "pml_thickness": (dict,),
    "source_x_m": (int, float),
    "source_y_m": (int, float),
    "record_depth_max_m": (int, float),
    "tilex_elements": (list,),
    "tiley_elements": (list,),
    "log_stride": (int,),
}

REQUIRED_CALLABLES = ["stf_func", "vp_m_s", "vs_m_s", "density_kg_m3"]


class ConfigValidationError(Exception):
    """Raised when config validation fails."""

    pass


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _validate_output_fields(fields: object, section_name: str) -> list[str]:
    if not isinstance(fields, (list, tuple)) or len(fields) == 0:
        raise ConfigValidationError(
            f"{section_name}.fields must be a non-empty list/tuple of field names"
        )
    result: list[str] = []
    seen: set[str] = set()
    for entry in fields:
        if not isinstance(entry, str) or entry not in VALID_OUTPUT_FIELDS:
            raise ConfigValidationError(
                f"{section_name}.fields contains invalid field {entry!r}; "
                f"expected subset of {VALID_OUTPUT_FIELDS}"
            )
        if entry in seen:
            raise ConfigValidationError(
                f"{section_name}.fields contains duplicate field {entry!r}"
            )
        seen.add(entry)
        result.append(entry)
    return result


def resolve_source_force_vector(mod: ModuleType) -> list[float]:
    """Return validated unnormalized 3D source force vector [fx, fy, fz]."""
    raw = getattr(mod, "source_force_vector", None)
    if raw is None:
        return [0.0, 0.0, 1.0]
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ConfigValidationError(
            f"source_force_vector must be a length-3 sequence, got {type(raw)}"
        )
    if len(raw) != 3:
        raise ConfigValidationError(f"source_force_vector must have length 3, got {len(raw)}")
    vector: list[float] = []
    for index, component in enumerate(raw):
        if not _is_real_number(component):
            raise ConfigValidationError(
                f"source_force_vector[{index}] must be a real number, got {component!r}"
            )
        value = float(component)
        if not math.isfinite(value):
            raise ConfigValidationError(
                f"source_force_vector[{index}] must be finite, got {value!r}"
            )
        vector.append(value)
    norm = math.sqrt(vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2)
    if norm <= 0.0:
        raise ConfigValidationError("source_force_vector must be non-zero")
    return vector


def resolve_wavefield_output(mod: ModuleType) -> dict:
    """Resolve and validate wavefield_output (synthesizing legacy defaults if omitted)."""
    legacy_precision = getattr(mod, "snapshot_precision", "float32")
    raw = getattr(mod, "wavefield_output", None)
    if raw is None:
        if not hasattr(mod, "output_dt_s"):
            raise ConfigValidationError(
                "Missing required config field: 'output_dt_s' (or define wavefield_output)"
            )
        output_dt_s = getattr(mod, "output_dt_s")
        if not _is_real_number(output_dt_s) or not math.isfinite(float(output_dt_s)):
            raise ConfigValidationError(
                f"output_dt_s must be a finite positive number, got {output_dt_s!r}"
            )
        if float(output_dt_s) <= 0.0:
            raise ConfigValidationError(f"output_dt_s must be > 0, got {output_dt_s}")
        _validate_snapshot_precision(legacy_precision)
        return {
            "enabled": True,
            "fields": ["strain"],
            "dt_s": float(output_dt_s),
            "precision": str(legacy_precision),
            "include_pml": False,
        }

    if not isinstance(raw, dict):
        raise ConfigValidationError(f"wavefield_output must be a dict, got {type(raw)}")
    unknown_keys = set(raw.keys()) - _WAVEFIELD_OUTPUT_KEYS
    if unknown_keys:
        raise ConfigValidationError(f"wavefield_output has unknown key(s): {sorted(unknown_keys)}")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigValidationError(
            f"wavefield_output.enabled must be a bool, got {type(enabled)}"
        )
    precision = raw.get("precision", legacy_precision)
    if not isinstance(precision, str):
        raise ConfigValidationError(
            f"wavefield_output.precision must be a string, got {type(precision)}"
        )
    _validate_snapshot_precision(precision)

    include_pml = raw.get("include_pml", False)
    if not isinstance(include_pml, bool):
        raise ConfigValidationError(
            f"wavefield_output.include_pml must be a bool, got {type(include_pml)}"
        )

    if not enabled:
        return {
            "enabled": False,
            "fields": [],
            "dt_s": 0.0,
            "precision": precision,
            "include_pml": include_pml,
        }

    fields = _validate_output_fields(raw.get("fields"), "wavefield_output")
    dt_raw = raw.get("dt_s", getattr(mod, "output_dt_s", None))
    if not _is_real_number(dt_raw) or not math.isfinite(float(dt_raw)) or float(dt_raw) <= 0.0:
        raise ConfigValidationError(
            f"wavefield_output.dt_s must be a finite positive number, got {dt_raw!r}"
        )
    return {
        "enabled": True,
        "fields": fields,
        "dt_s": float(dt_raw),
        "precision": precision,
        "include_pml": include_pml,
    }


def resolve_station_output(mod: ModuleType) -> dict:
    """Resolve and validate station_output (disabled by default when omitted)."""
    raw = getattr(mod, "station_output", None)
    if raw is None:
        return {
            "enabled": False,
            "fields": [],
            "dt_s": 0.0,
            "precision": "float32",
            "stations": [],
        }

    if not isinstance(raw, dict):
        raise ConfigValidationError(f"station_output must be a dict, got {type(raw)}")
    unknown_keys = set(raw.keys()) - _STATION_OUTPUT_KEYS
    if unknown_keys:
        raise ConfigValidationError(f"station_output has unknown key(s): {sorted(unknown_keys)}")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigValidationError(f"station_output.enabled must be a bool, got {type(enabled)}")

    precision = raw.get("precision", "float32")
    if not isinstance(precision, str):
        raise ConfigValidationError(
            f"station_output.precision must be a string, got {type(precision)}"
        )
    _validate_snapshot_precision(precision)

    if not enabled:
        return {
            "enabled": False,
            "fields": [],
            "dt_s": 0.0,
            "precision": precision,
            "stations": [],
        }

    fields = _validate_output_fields(raw.get("fields"), "station_output")
    wavefield_raw = getattr(mod, "wavefield_output", None)
    fallback_dt = None
    if isinstance(wavefield_raw, dict) and wavefield_raw.get("enabled", True):
        fallback_dt = wavefield_raw.get("dt_s")
    if fallback_dt is None:
        fallback_dt = getattr(mod, "output_dt_s", None)
    dt_raw = raw.get("dt_s", fallback_dt)
    if not _is_real_number(dt_raw) or not math.isfinite(float(dt_raw)) or float(dt_raw) <= 0.0:
        raise ConfigValidationError(
            f"station_output.dt_s must be a finite positive number, got {dt_raw!r}"
        )

    stations_raw = raw.get("stations")
    if not isinstance(stations_raw, (list, tuple)) or len(stations_raw) == 0:
        raise ConfigValidationError("station_output.stations must be a non-empty list of dicts")

    stations: list[dict] = []
    seen_names: set[str] = set()
    for index, item in enumerate(stations_raw):
        if not isinstance(item, dict):
            raise ConfigValidationError(
                f"station_output.stations[{index}] must be a dict, got {type(item)}"
            )
        unknown_item_keys = set(item.keys()) - _STATION_ITEM_KEYS
        if unknown_item_keys:
            raise ConfigValidationError(
                f"station_output.stations[{index}] has unknown key(s): {sorted(unknown_item_keys)}"
            )
        name = item.get("name")
        if not isinstance(name, str) or not name or "/" in name or "\x00" in name:
            raise ConfigValidationError(
                f"station_output.stations[{index}].name must be a non-empty ASCII string "
                "without '/' or NUL"
            )
        try:
            name.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ConfigValidationError(
                f"station_output.stations[{index}].name must be ASCII, got {name!r}"
            ) from exc
        if name in seen_names:
            raise ConfigValidationError(
                f"station_output.stations contains duplicate name {name!r}"
            )
        seen_names.add(name)

        coords: dict[str, float] = {}
        for axis in ("x_m", "y_m", "z_m"):
            if axis not in item:
                raise ConfigValidationError(
                    f"station_output.stations[{index}] missing required field '{axis}'"
                )
            coord_val = item[axis]
            if not _is_real_number(coord_val) or not math.isfinite(float(coord_val)):
                raise ConfigValidationError(
                    f"station_output.stations[{index}].{axis} must be a finite real number, "
                    f"got {coord_val!r}"
                )
            coords[axis] = float(coord_val)

        allow_pml = item.get("allow_pml", False)
        if not isinstance(allow_pml, bool):
            raise ConfigValidationError(
                f"station_output.stations[{index}].allow_pml must be a bool, got {type(allow_pml)}"
            )
        stations.append({"name": name, **coords, "allow_pml": allow_pml})

    return {
        "enabled": True,
        "fields": fields,
        "dt_s": float(dt_raw),
        "precision": precision,
        "stations": stations,
    }


def load_config(config_path: str, validate: bool = True) -> ModuleType:
    """Load a Python config script as a module and optionally validate.

    Args:
        config_path: Path to config.py file.
        validate: If True, validate all required fields.

    Returns:
        The loaded config module.
    """
    path = Path(config_path).resolve()
    if not path.exists():
        raise ConfigValidationError(f"Config file not found: {config_path}")

    # Derive unique module name from path
    module_name = f"_config_{path.stem}_{id(path)}"

    # Add parent dir to sys.path temporarily
    parent_dir = str(path.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ConfigValidationError(f"Could not load config file: {config_path}")

    mod = importlib.util.module_from_spec(spec)
    # Store original sys.path to restore later
    old_path = sys.path[:]

    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        raise ConfigValidationError(f"Error executing config file: {e}") from e
    finally:
        sys.path = old_path

    if validate:
        validate_config(mod)

    return mod


def validate_config(mod: ModuleType) -> None:
    """Validate a loaded config module.

    Checks required attributes, their types, and valid ranges.

    Raises:
        ConfigValidationError: If any validation fails.
    """
    # Check required scalar attributes
    for key, expected_types in REQUIRED_KEYS.items():
        if not hasattr(mod, key):
            raise ConfigValidationError(f"Missing required config field: '{key}'")
        val = getattr(mod, key)
        if not isinstance(val, expected_types):
            raise ConfigValidationError(
                f"Config field '{key}' has wrong type. Expected {expected_types}, got {type(val)}"
            )

    # Check required callables
    for name in REQUIRED_CALLABLES:
        if not hasattr(mod, name):
            raise ConfigValidationError(f"Missing required config callable: '{name}'")
        fn = getattr(mod, name)
        if not callable(fn):
            raise ConfigValidationError(f"Config field '{name}' must be callable, got {type(fn)}")

    # Validate ranges
    _validate_range(mod)
    _validate_pml_thickness(mod.pml_thickness)
    _validate_tile_sizes(mod)
    resolve_source_force_vector(mod)
    resolve_wavefield_output(mod)
    resolve_station_output(mod)


def _validate_range(mod: ModuleType) -> None:
    """Validate numeric ranges for config fields."""
    errors = []

    if mod.polynomial_order < 1:
        errors.append(f"polynomial_order must be >= 1, got {mod.polynomial_order}")

    if hasattr(mod, "output_dt_s") and mod.output_dt_s <= 0:
        errors.append(f"output_dt_s must be > 0, got {mod.output_dt_s}")

    if mod.total_duration_s <= 0:
        errors.append(f"total_duration_s must be > 0, got {mod.total_duration_s}")

    if not (0 < mod.cfl_safety < 1):
        errors.append(f"cfl_safety must be between 0 and 1, got {mod.cfl_safety}")

    if mod.storage_limit_gb <= 0:
        errors.append(f"storage_limit_gb must be > 0, got {mod.storage_limit_gb}")

    if mod.n_ranks < 1:
        errors.append(f"n_ranks must be >= 1, got {mod.n_ranks}")

    if mod.log_stride < 1:
        errors.append(f"log_stride must be >= 1, got {mod.log_stride}")

    if errors:
        raise ConfigValidationError("; ".join(errors))


def _validate_pml_thickness(pml: dict) -> None:
    """Validate pml_thickness dict."""
    required_keys = {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"}
    if set(pml.keys()) != required_keys:
        raise ConfigValidationError(
            f"pml_thickness must have keys {required_keys}, got {set(pml.keys())}"
        )
    for key, val in pml.items():
        if not isinstance(val, int) or val < 0:
            raise ConfigValidationError(f"pml_thickness['{key}'] must be >= 0 integer, got {val}")


def _validate_tile_sizes(mod: ModuleType) -> None:
    """Validate tilex_elements and tiley_elements against mesh dims and PML."""
    tilex = getattr(mod, "tilex_elements", [])
    tiley = getattr(mod, "tiley_elements", [])
    pml = getattr(mod, "pml_thickness", {})
    nx = getattr(mod, "nx_elements", 0)
    ny = getattr(mod, "ny_elements", 0)

    if not isinstance(tilex, list) or not tilex:
        raise ConfigValidationError("tilex_elements must be a non-empty list")
    if not isinstance(tiley, list) or not tiley:
        raise ConfigValidationError("tiley_elements must be a non-empty list")

    for val in tilex:
        if not isinstance(val, int) or val < 1:
            raise ConfigValidationError(f"tilex_elements values must be positive ints, got {val}")
    for val in tiley:
        if not isinstance(val, int) or val < 1:
            raise ConfigValidationError(f"tiley_elements values must be positive ints, got {val}")

    nx_interior = nx - pml.get("xmin", 0) - pml.get("xmax", 0)
    ny_interior = ny - pml.get("ymin", 0) - pml.get("ymax", 0)

    if sum(tilex) != nx_interior:
        raise ConfigValidationError(
            f"sum(tilex_elements)={sum(tilex)} != nx_interior={nx_interior} "
            f"(nx={nx} - pml_xmin={pml.get('xmin', 0)} - pml_xmax={pml.get('xmax', 0)})"
        )
    if sum(tiley) != ny_interior:
        raise ConfigValidationError(
            f"sum(tiley_elements)={sum(tiley)} != ny_interior={ny_interior} "
            f"(ny={ny} - pml_ymin={pml.get('ymin', 0)} - pml_ymax={pml.get('ymax', 0)})"
        )


def _validate_snapshot_precision(precision: str) -> None:
    """Validate snapshot_precision."""
    if precision not in ("float32", "float64"):
        raise ConfigValidationError(
            f"snapshot_precision must be 'float32' or 'float64', got '{precision}'"
        )
