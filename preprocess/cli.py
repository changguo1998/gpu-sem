"""Preprocessor entry point — adaptive Python + C++ accelerator pipeline.

Linear workflow: each step function checks if C++ accelerator is available.
If available: writes inputs to HDF5, runs C++ binary, reads outputs from HDF5.
If unavailable: runs pure Python implementation.
"""

from __future__ import annotations

import logging
import math
import os
import shlex
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np

from preprocess.config_loader import load_config, resolve_station_output, resolve_wavefield_output
from preprocess.topology_reader import read_topology

# ── Logging ──


def setup_logging(log_dir: str = "log") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "preprocess.log")
    logger = logging.getLogger("preprocess")
    logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)-7s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[preprocess] %(message)s"))
    logger.addHandler(ch)
    logger.info(f"Log file: {os.path.abspath(log_path)}")
    return logger


logger: logging.Logger | None = None


def _profile_record(profile: dict[str, float] | None, name: str, started_at: float) -> None:
    """Accumulate one pipeline stage when performance debugging is enabled."""
    if profile is not None:
        profile[name] = profile.get(name, 0.0) + time.perf_counter() - started_at


def _profile_report(profile: dict[str, float] | None, total_s: float) -> None:
    """Print machine-readable per-stage timings in pipeline order."""
    if profile is None:
        return
    measured_s = sum(profile.values())
    profile["unclassified"] = max(0.0, total_s - measured_s)
    for name, elapsed_s in profile.items():
        percent = 100.0 * elapsed_s / total_s if total_s > 0.0 else 0.0
        logger.info(f"[profile] stage={name} seconds={elapsed_s:.6f} percent={percent:.3f}%")
    logger.info(f"[profile] total seconds={total_s:.6f}")


# ── Accelerator binary discovery ──


_PREPROCESS_BINARY: str | None = None


def _find_binary(name: str, extra_dirs: list[str] | None = None) -> str | None:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(this_dir)
    candidates: list[str] = []
    bin_dir_env = os.environ.get("GF_BIN_DIR")
    if bin_dir_env:
        candidates.append(os.path.join(bin_dir_env, name))
    # Project bin/ and bin-debug/
    candidates.append(os.path.join(project_root, "bin", name))
    candidates.append(os.path.join(project_root, "bin-debug", name))
    # Source-adjacent
    candidates.append(os.path.join(this_dir, "cpp", name))
    candidates.append(os.path.join(this_dir, "cpp", "bin", name))
    candidates.append(os.path.join(this_dir, "cpp", "build", name))
    # PATH
    which_bin = shutil.which(name)
    if which_bin:
        candidates.append(which_bin)
    # Extra
    if extra_dirs:
        for d in extra_dirs:
            candidates.append(os.path.join(d, name))
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    return None


def _ensure_domain_attrs(model_path: str, domain_bounds: dict[str, float]) -> None:
    """Ensure /domain/ attributes exist in model.h5 (C++ reads them)."""
    try:
        with h5py.File(model_path, "a") as f:
            dom = f.require_group("domain")
            for key in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
                if key not in dom.attrs:
                    dom.attrs[key] = float(domain_bounds[key])
    except Exception:
        logger.warning("Could not write domain attrs to model.h5", exc_info=True)


def _init_accelerators() -> None:
    global _PREPROCESS_BINARY
    _PREPROCESS_BINARY = _find_binary("gf_preprocess")


def _run_binary(
    binary: str, args: list[str], timeout: int = 600, desc: str = ""
) -> subprocess.CompletedProcess | None:
    cmd = [binary] + args
    if desc:
        logger.info(f"Running {desc}: {' '.join(shlex.quote(str(x)) for x in cmd)}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        logger.warning(f"Binary not found: {binary}")
        return None
    except subprocess.TimeoutExpired:
        logger.warning(f"{desc or binary} timed out after {timeout}s")
        return None
    if proc.returncode != 0:
        logger.warning(f"{desc or binary} exit code {proc.returncode}")
        if proc.stderr.strip():
            for line in proc.stderr.strip().split("\n")[-5:]:
                logger.warning(f"  stderr: {line}")
        return None
    if proc.stderr.strip():
        for line in proc.stderr.strip().split("\n"):
            logger.debug(f"  [{desc or 'C++'}] {line}")
    return proc


# ── Adaptive step functions ──


def step_gll_geometry(
    model_path: str, topology: object, config: object, domain_bounds: dict[str, float]
) -> dict:
    """Compute GLL geometry + CFL h_min. C++ accelerator if available."""
    N = int(config.polynomial_order)
    if _PREPROCESS_BINARY is not None:
        # Ensure domain attrs for C++
        _ensure_domain_attrs(model_path, domain_bounds)

        pml = getattr(config, "pml_thickness", {}) or {}
        args = [
            os.path.abspath(model_path),
            "--N",
            str(N),
            "--cfl-safety",
            str(float(config.cfl_safety)),
            "--nx",
            str(int(getattr(config, "nx_elements", 0))),
            "--ny",
            str(int(getattr(config, "ny_elements", 0))),
        ]
        for face in ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]:
            thick = int(pml.get(face, 0))
            if thick > 0:
                args.extend([f"--pml-{face}", str(thick)])
        proc = _run_binary(_PREPROCESS_BINARY, ["stage1"] + args, desc="C++ stage1 (GLL+CFL)")
        if proc is not None:
            # Parse CFL info from stdout
            h_min = None
            for line in proc.stdout.strip().split("\n"):
                line = line.strip()
                if line.startswith("H_MIN="):
                    h_min = float(line.split("=", 1)[1])
            if h_min is None:
                logger.warning("C++ stage1 didn't print H_MIN — falling to Python")
            else:
                # Read results from HDF5
                with h5py.File(model_path, "r") as f:
                    fld = f["field/element"]
                    coords = np.array(fld["coords"], dtype=np.float64)
                    jacobian = np.array(fld["jacobian"], dtype=np.float64)
                    dxi_dx = np.array(fld["dxi_dx"], dtype=np.float64)
                    mass = np.array(fld["mass"], dtype=np.float64)
                logger.info(f"  C++ GLL: coords={coords.shape}, h_min={h_min:.4e}")
                return {
                    "coords": coords,
                    "jacobian": jacobian,
                    "dxi_dx": dxi_dx,
                    "mass": mass,
                    "h_min": h_min,
                    "used_cpp": True,
                }

    # Python fallback
    logger.info("Computing GLL geometry (Python)...")
    from preprocess.gll_geometry import compute_gll_geometry

    t0 = time.time()
    coords, jacobian, dxi_dx, mass = compute_gll_geometry(topology, N)
    # Compute h_min via compute_cfl_dt with unit vp (isolates h_min)
    from preprocess.cfl_validator import CPML_K_MAX_PML, compute_cfl_dt

    unit_vp = np.ones(coords.shape[:-1], dtype=np.float64)
    # compute_cfl_dt includes the PML stretching factor; undo it to recover
    # the geometric spacing used by the later material-dependent CFL step.
    h_min = compute_cfl_dt(coords, unit_vp, 1.0) * np.sqrt(CPML_K_MAX_PML)
    logger.info(f"  Python GLL: {time.time() - t0:.2f}s, h_min={h_min:.4e}")
    return {
        "coords": coords,
        "jacobian": jacobian,
        "dxi_dx": dxi_dx,
        "mass": mass,
        "h_min": h_min,
        "used_cpp": False,
    }


def step_boundary_detection(
    model_path: str,
    topology: object,
    config: object,
    domain_bounds: dict[str, float],
    gll_result: dict,
) -> np.ndarray:
    """Detect free/absorbing boundaries. C++ accelerator result if available."""
    # If C++ stage1 ran, boundary_tag is already in HDF5
    if gll_result.get("used_cpp"):
        with h5py.File(model_path, "r") as f:
            if "field/surface/boundary_tag" in f:
                bt = np.array(f["field/surface/boundary_tag"], dtype=np.int64)
                logger.info(f"Using C++ boundary_tag ({bt.shape[0]} surfaces)")
                return bt

    # Python fallback
    logger.info("Detecting boundaries (Python)...")
    from preprocess.boundary_detector import detect_boundaries

    pml_thickness = getattr(config, "pml_thickness", {}) or {}
    boundary_tag, _ = detect_boundaries(
        topology, domain_bounds, absorb_zmin=int(pml_thickness.get("zmin", 0)) > 0
    )
    return boundary_tag


def step_pml(
    model_path: str,
    topology: object,
    config: object,
    domain_bounds: dict[str, float],
    coords: np.ndarray,
    gll_result: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """PML expansion + damping. C++ accelerator result if available."""
    n_cell = topology.n_cell
    N = int(config.polynomial_order)
    n_gll = N + 1

    # If C++ stage1 ran, is_pml and damping are in HDF5
    if gll_result.get("used_cpp"):
        with h5py.File(model_path, "r") as f:
            fld = f.get("field/element")
            if fld is not None and "is_pml" in fld and "damping" in fld:
                is_pml = np.array(fld["is_pml"], dtype=np.bool_)
                damping = np.array(fld["damping"], dtype=np.float64)
                logger.info(f"Using C++ PML: is_pml count={int(is_pml.sum())}")
                return is_pml, damping

    # Python fallback: PML expansion
    logger.info("Expanding PML (Python)...")
    pml_thickness_cfg = getattr(config, "pml_thickness", {}) or {}
    nx = int(getattr(config, "nx_elements", 0))
    ny = int(getattr(config, "ny_elements", 0))
    nz = n_cell // (nx * ny) if nx * ny > 0 else 0

    if nx * ny * nz == n_cell:
        is_pml = np.zeros(n_cell, dtype=np.bool_)
        cnt = {
            "xmin": int(pml_thickness_cfg.get("xmin", 0)),
            "xmax": int(pml_thickness_cfg.get("xmax", 0)),
            "ymin": int(pml_thickness_cfg.get("ymin", 0)),
            "ymax": int(pml_thickness_cfg.get("ymax", 0)),
            "zmin": int(pml_thickness_cfg.get("zmin", 0)),
            "zmax": int(pml_thickness_cfg.get("zmax", 0)),
        }
        for e in range(n_cell):
            i = e % nx
            j = (e // nx) % ny
            k = e // (nx * ny)
            if (
                i < cnt["xmin"]
                or i >= nx - cnt["xmax"]
                or j < cnt["ymin"]
                or j >= ny - cnt["ymax"]
                or k < cnt["zmin"]
                or k >= nz - cnt["zmax"]
            ):
                is_pml[e] = True
    else:
        from preprocess.boundary_detector import detect_boundaries

        _, is_pml = detect_boundaries(
            topology, domain_bounds, absorb_zmin=int(pml_thickness_cfg.get("zmin", 0)) > 0
        )

    # PML damping (Python)
    logger.info("Computing PML damping (Python)...")
    try:
        from preprocess.pml import compute_pml_damping

        widths = _physical_pml_widths(config, coords) if nx * ny * nz == n_cell else None
        damping = compute_pml_damping(
            topology, coords, pml_thickness_cfg, domain_bounds, is_pml, widths
        )
    except ImportError:
        damping = np.zeros((n_cell, n_gll, n_gll, n_gll), dtype=np.float64)
        logger.info("  pml.py not available — damping = 0")

    return is_pml, damping


def step_material_interpolation(config: object, coords: np.ndarray) -> tuple:
    """Interpolate material properties (always Python — user callables)."""
    material_model_path = getattr(config, "model_path", None)
    logger.info("Loading material model (Python)...")
    t0 = time.time()
    from preprocess.model_loader import load_and_interpolate

    vp, vs, density = load_and_interpolate(material_model_path, coords, config=config)
    logger.info(f"  material interpolation: {time.time() - t0:.2f}s")
    return vp, vs, density


def _physical_pml_widths(config: object, coords: np.ndarray) -> dict[str, float]:
    """Convert configured PML element counts to physical face widths."""
    pml_thickness = getattr(config, "pml_thickness", {}) or {}
    nx_elements = int(getattr(config, "nx_elements", 1))
    ny_elements = int(getattr(config, "ny_elements", 1))
    n_cell = int(coords.shape[0])
    nz_elements = n_cell // (nx_elements * ny_elements)
    if nx_elements * ny_elements * nz_elements != n_cell:
        sizes = np.ptp(coords.reshape(-1, 3), axis=0) / [
            nx_elements,
            ny_elements,
            max(nz_elements, 1),
        ]
        return {
            axis + side: float(sizes[i] * pml_thickness.get(axis + side, 0))
            for i, axis in enumerate("xyz")
            for side in ("min", "max")
        }
    grid = coords.reshape(nz_elements, ny_elements, nx_elements, -1, 3)
    widths = {}
    for axis, label in enumerate("xyz"):
        for side in ("min", "max"):
            face = label + side
            count = int(pml_thickness.get(face, 0))
            if not 0 <= count <= grid.shape[2 - axis]:
                raise ValueError(f"Invalid PML layer count for {face}")
            selection = [slice(None)] * 3
            selection[2 - axis] = slice(count) if side == "min" else slice(-count, None)
            widths[face] = float(np.ptp(grid[tuple(selection)][..., axis])) if count else 0.0
    return widths


def step_lame_and_cfl(
    model_path: str,
    config: object,
    vp: np.ndarray,
    vs: np.ndarray,
    density: np.ndarray,
    coords: np.ndarray,
    h_min: float,
    wavefield_output_cfg: dict | None = None,
    station_output_cfg: dict | None = None,
) -> dict:
    """Compute λ/μ, CFL solver_dt, nsteps. C++ stage2 if available."""
    N = int(config.polynomial_order)
    pml_thickness = getattr(config, "pml_thickness", {}) or {}
    pml_widths = _physical_pml_widths(config, coords)

    if wavefield_output_cfg is None:
        wavefield_output_cfg = resolve_wavefield_output(config)
    if station_output_cfg is None:
        station_output_cfg = resolve_station_output(config)

    output_intervals_s: dict[str, float] = {}
    if wavefield_output_cfg["enabled"]:
        output_intervals_s["wavefield"] = float(wavefield_output_cfg["dt_s"])
    if station_output_cfg["enabled"]:
        output_intervals_s["station"] = float(station_output_cfg["dt_s"])

    wavefield_dt_s = float(output_intervals_s.get("wavefield", 0.0))
    station_dt_s = float(output_intervals_s.get("station", 0.0))
    legacy_output_dt = (
        wavefield_dt_s
        if wavefield_dt_s > 0.0
        else (station_dt_s if station_dt_s > 0.0 else float(getattr(config, "output_dt_s", 0.0)))
    )
    legacy_precision = str(
        wavefield_output_cfg.get("precision", getattr(config, "snapshot_precision", "float32"))
    )

    if _PREPROCESS_BINARY is not None:
        # Write vp/vs/density + config to HDF5, run stage2
        logger.info("Writing material arrays for C++ stage2...")
        with h5py.File(model_path, "a") as f:
            fld = f.require_group("field/element")
            for name, arr in [("vp", vp), ("vs", vs), ("density", density)]:
                if name in fld:
                    del fld[name]
                fld.create_dataset(name, data=arr, compression=None)
            cfg = f.require_group("config")
            cfg_attrs = {
                "cfl_safety": float(config.cfl_safety),
                "output_dt_s": legacy_output_dt,
                "wavefield_dt_s": wavefield_dt_s,
                "station_dt_s": station_dt_s,
                "total_duration_s": float(config.total_duration_s),
                "n_ranks": int(config.n_ranks),
                "snapshot_precision": np.bytes_(legacy_precision.encode()),
                "storage_limit_gb": float(getattr(config, "storage_limit_gb", 100.0)),
                "record_depth_max_m": float(config.record_depth_max_m),
                "nx_elements": int(config.nx_elements),
                "ny_elements": int(config.ny_elements),
                "NGLL": N + 1,
            }
            for face in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
                cfg_attrs[f"pml_{face}"] = int(pml_thickness.get(face, 0))
            for key, val in cfg_attrs.items():
                cfg.attrs[key] = val

        from preprocess.stage2_runner import run_stage2

        try:
            stats = run_stage2(model_path)
        except RuntimeError as e:
            logger.warning(f"C++ stage2 failed: {e}")
            stats = None

        if stats:
            # Read results from HDF5
            with h5py.File(model_path, "r") as f:
                lam = np.array(f["field/element/lambda"])
                mu = np.array(f["field/element/mu"])
            solver_dt = float(stats.get("STAT_SOLVER_DT", "0"))
            snapshot_stride = int(stats.get("STAT_SNAPSHOT_STRIDE", "1"))
            wavefield_stride = int(
                stats.get(
                    "STAT_WAVEFIELD_STRIDE", str(snapshot_stride if wavefield_dt_s > 0 else 0)
                )
            )
            station_stride = int(stats.get("STAT_STATION_STRIDE", "0"))
            nsteps = int(stats.get("STAT_NSTEPS", "0"))
            cfl_dt = float(stats.get("STAT_CFL_DT", "0"))
            elastic_cfl_dt = float(stats.get("STAT_ELASTIC_CFL_DT", cfl_dt))
            cpml_dt_limit = float(stats.get("STAT_CPML_DT_LIMIT", "inf"))

            # Delete temp material arrays
            with h5py.File(model_path, "a") as f:
                fld = f["field/element"]
                for name in ["vp", "vs", "density"]:
                    if name in fld:
                        del fld[name]

            logger.info(
                f"  C++ λ/μ: elastic_cfl_dt={elastic_cfl_dt:.6e}, "
                f"cpml_dt_limit={cpml_dt_limit:.6e}, solver_dt={solver_dt:.6e}, "
                f"nsteps={nsteps}"
            )
            logger.info(f"  C++ stats: λ min={stats.get('STAT_LAM_MIN', '?')}")
            return {
                "lam": lam,
                "mu": mu,
                "solver_dt": solver_dt,
                "snapshot_stride": snapshot_stride,
                "wavefield_stride": wavefield_stride,
                "station_stride": station_stride,
                "nsteps": nsteps,
                "cfl_dt": cfl_dt,
                "elastic_cfl_dt": elastic_cfl_dt,
                "cpml_dt_limit": cpml_dt_limit,
                "used_cpp": True,
            }

    # Python fallback
    logger.info("Computing λ/μ (Python)...")
    mu = density * vs**2
    lam = density * (vp**2 - 2.0 * vs**2)

    logger.info("Computing CFL (Python)...")
    from preprocess.cfl_validator import (
        CPML_K_MAX_PML,
        compute_cpml_stability_dt,
        compute_multi_output_solver_dt,
    )

    vp_max = float(vp.max())
    elastic_cfl_dt = float(config.cfl_safety) * h_min / (vp_max * np.sqrt(CPML_K_MAX_PML))
    cpml_dt_limit = compute_cpml_stability_dt(pml_widths, vp_max)
    cfl_dt = min(elastic_cfl_dt, cpml_dt_limit)
    solver_dt, strides = compute_multi_output_solver_dt(output_intervals_s, cfl_dt)
    wavefield_stride = int(strides.get("wavefield", 0))
    station_stride = int(strides.get("station", 0))
    snapshot_stride = wavefield_stride if wavefield_stride > 0 else max(station_stride, 1)
    nsteps = math.ceil(float(config.total_duration_s) / solver_dt)
    logger.info(
        f"  elastic_cfl_dt={elastic_cfl_dt:.6e}, cpml_dt_limit={cpml_dt_limit:.6e}, "
        f"solver_dt={solver_dt:.6e}, wavefield_stride={wavefield_stride}, "
        f"station_stride={station_stride}, nsteps={nsteps}"
    )

    return {
        "lam": lam,
        "mu": mu,
        "solver_dt": solver_dt,
        "snapshot_stride": snapshot_stride,
        "wavefield_stride": wavefield_stride,
        "station_stride": station_stride,
        "nsteps": nsteps,
        "cfl_dt": cfl_dt,
        "elastic_cfl_dt": elastic_cfl_dt,
        "cpml_dt_limit": cpml_dt_limit,
        "used_cpp": False,
    }


# ── Main pipeline ──


def write_attenuation_if_configured(
    model_path, config, n_cell, n_gll, logger=None, fields=None
) -> bool:
    """Step 10b (config-driven): SLS attenuation auto-injection.

    When ``config`` exposes ``q_mu``/``q_kappa`` (the canonical visco parameter
    settings), compute independent shear and bulk relaxation times. When
    ``fields`` is supplied, add them before model/partition writing; otherwise
    write them directly to model.h5 for compatibility with standalone callers.
    ``n_sls`` is clamped to the solver-fixed N_SLS=3.

    Returns True when attenuation was written, False when the config carries no
    q_mu/q_kappa (skipped). ``logger`` is optional (None => silent).
    """
    q_mu_val = getattr(config, "q_mu", None)
    q_kappa_val = getattr(config, "q_kappa", None)
    if q_mu_val is None or q_kappa_val is None:
        if logger:
            logger.info("  SLS attenuation skipped (q_mu/q_kappa not set in config)")
        return False

    n_sls = int(getattr(config, "n_sls", 3))
    if n_sls != 3:
        if logger:
            logger.warning(
                "  n_sls=%d != solver fixed N_SLS=3 "
                "(forward/share/include/gf/attenuation.hpp) - clamping to 3",
                n_sls,
            )
        n_sls = 3
    f0_attenuation = float(
        getattr(
            config, "attenuation_reference_frequency_hz", getattr(config, "f0_for_pml_hz", 2.0)
        )
    )
    if logger:
        logger.info(
            f"Writing SLS attenuation (q_mu={q_mu_val}, q_kappa={q_kappa_val}, "
            f"n_sls={n_sls}, f0={f0_attenuation} Hz)..."
        )

    import numpy as np

    from preprocess.attenuation import (
        compute_tau_from_q,
        compute_unrelaxed_modulus_scale,
        write_attenuation_to_model,
    )

    def quality_field(value):
        if callable(value):
            if fields is None:
                raise ValueError("Depth-dependent Q requires GLL coordinates")
            from preprocess.material_sampling import sample_materials

            def evaluate(xyz):
                samples = np.asarray(value(xyz[:, 2]), dtype=np.float64)
                return np.broadcast_to(samples, (len(xyz),))

            return sample_materials(fields["coords"], [evaluate])[0]
        return np.full((n_cell, n_gll, n_gll, n_gll), value, dtype=np.float64)

    q_mu_arr = quality_field(q_mu_val)
    q_kappa_arr = quality_field(q_kappa_val)
    if fields is None:
        write_attenuation_to_model(model_path, q_kappa_arr, q_mu_arr, n_gll, n_sls, f0_attenuation)
    else:
        tau_sigma, tau_epsilon_mu = compute_tau_from_q(q_mu_arr, n_gll, n_sls, f0_attenuation)
        _, tau_epsilon_kappa = compute_tau_from_q(q_kappa_arr, n_gll, n_sls, f0_attenuation)
        fields.update(
            {
                "tau_sigma": tau_sigma,
                "tau_epsilon_mu": tau_epsilon_mu,
                "tau_epsilon_kappa": tau_epsilon_kappa,
                "q_mu": q_mu_arr,
                "q_kappa": q_kappa_arr,
                "attenuation_reference_frequency_hz": f0_attenuation,
            }
        )
        shear_scale = compute_unrelaxed_modulus_scale(tau_sigma, tau_epsilon_mu, f0_attenuation)
        bulk_scale = compute_unrelaxed_modulus_scale(tau_sigma, tau_epsilon_kappa, f0_attenuation)
        shear_modulus_reference = fields["mu"]
        bulk_modulus_reference = fields["lambda"] + 2.0 * shear_modulus_reference / 3.0
        fields["mu"] = shear_modulus_reference * shear_scale
        fields["lambda"] = bulk_modulus_reference * bulk_scale - 2.0 * fields["mu"] / 3.0
    if logger:
        logger.info("  attenuation write done")
    return True


def main() -> None:
    global logger
    logger = setup_logging()
    start = time.perf_counter()
    profile: dict[str, float] | None = {} if os.getenv("GF_PRE_PROFILE") is not None else None
    if profile is not None:
        logger.info("Performance profiling enabled (GF_PRE_PROFILE=1)")
    stage_start = time.perf_counter()

    model_path = os.path.abspath("model.h5")
    config_path = os.path.abspath("config.py")

    logger.info(f"Loading config: {config_path}")
    config = load_config(config_path)

    logger.info(f"Reading topology from: {model_path}")
    topology = read_topology(model_path)
    n_cell = topology.n_cell
    N = int(config.polynomial_order)
    n_gll = N + 1

    v2c = topology.vertex_to_coord
    domain_bounds = {
        "xmin": float(v2c[:, 0].min()),
        "xmax": float(v2c[:, 0].max()),
        "ymin": float(v2c[:, 1].min()),
        "ymax": float(v2c[:, 1].max()),
        "zmin": float(v2c[:, 2].min()),
        "zmax": float(v2c[:, 2].max()),
    }
    logger.info(f"Domain bounds: {domain_bounds}")

    # Init accelerators
    _init_accelerators()
    if _PREPROCESS_BINARY:
        logger.info(f"C++ preprocessor found: {_PREPROCESS_BINARY}")
    _profile_record(profile, "config_topology_read", stage_start)

    # config.py contains arbitrary Python material and STF callables, so it
    # cannot be represented by gf_preprocess run's compile-time C++ config.
    # Keep config.py authoritative and use C++ only for compatible stages.

    # ── Step 1: GLL geometry + CFL h_min ──
    stage_start = time.perf_counter()
    gll = step_gll_geometry(model_path, topology, config, domain_bounds)
    coords = gll["coords"]
    jacobian = gll["jacobian"]
    dxi_dx = gll["dxi_dx"]
    mass = gll["mass"]
    h_min = gll["h_min"]
    _profile_record(profile, "gll_geometry", stage_start)

    # ── Step 2: Boundary detection ──
    stage_start = time.perf_counter()
    boundary_tag = step_boundary_detection(model_path, topology, config, domain_bounds, gll)
    _profile_record(profile, "boundary_detection", stage_start)

    # ── Step 3: PML ──
    stage_start = time.perf_counter()
    is_pml, damping = step_pml(model_path, topology, config, domain_bounds, coords, gll)
    _profile_record(profile, "pml", stage_start)

    # ── Step 4: Material interpolation ──
    stage_start = time.perf_counter()
    vp, vs, density = step_material_interpolation(config, coords)
    mass = mass * density
    _profile_record(profile, "material_interpolation", stage_start)

    # ── Step 5: λ/μ + CFL solver_dt ──
    wavefield_output_cfg = resolve_wavefield_output(config)
    station_output_cfg = resolve_station_output(config)
    stage_start = time.perf_counter()
    lame = step_lame_and_cfl(
        model_path,
        config,
        vp,
        vs,
        density,
        coords,
        h_min,
        wavefield_output_cfg=wavefield_output_cfg,
        station_output_cfg=station_output_cfg,
    )
    lam = lame["lam"]
    mu = lame["mu"]
    solver_dt = lame["solver_dt"]
    snapshot_stride = lame["snapshot_stride"]
    wavefield_stride = lame["wavefield_stride"]
    station_stride = lame["station_stride"]
    nsteps = lame["nsteps"]
    _profile_record(profile, "lame_cfl", stage_start)

    # ── Step 5b: C-PML parameters ──
    stage_start = time.perf_counter()
    f0_for_pml = getattr(config, "f0_for_pml_hz", 2.0)
    pml_widths = _physical_pml_widths(config, coords)
    logger.info(f"Computing C-PML parameters (f0={f0_for_pml} Hz, dt={solver_dt:.4e} s)...")
    from preprocess.pml_cpml import apply_cpml_mass_correction, compute_cpml_parameters

    cpml_params = compute_cpml_parameters(
        coords, is_pml, domain_bounds, pml_widths, vp, f0_for_pml, solver_dt
    )
    mass = apply_cpml_mass_correction(
        mass, cpml_params["pml_K"], cpml_params["pml_d"], cpml_params["pml_region"], solver_dt
    )
    n_pml_val = int(is_pml.sum())
    logger.info(f"  PML elements: {n_pml_val}, regions: {np.unique(cpml_params['pml_region'])}")
    _profile_record(profile, "cpml_parameters", stage_start)

    # ── Step 6: Source location ──
    stage_start = time.perf_counter()
    source_z = getattr(config, "source_z_m", None)
    if source_z is None:
        source_z = float(domain_bounds["zmin"])
        logger.info("Locating source on free surface...")
    else:
        logger.info(f"Locating BURIED source at depth z={source_z} m...")
    from preprocess.source_locator import locate_source

    source_xyz_arr = np.array([config.source_x_m, config.source_y_m, source_z], dtype=np.float64)
    src_result = locate_source(topology, source_xyz_arr, coords, boundary_tag, N, is_pml=is_pml)
    mode_label = "BURIED" if source_z != float(domain_bounds["zmin"]) else "on free surface"
    logger.info(
        f"  Source at ({config.source_x_m}, {config.source_y_m}, {source_z}), "
        f"{mode_label}, in {src_result['n_src_cell']} element(s)"
    )
    _profile_record(profile, "source_location", stage_start)

    # ── Step 6b: Station location ──
    station_loc_result = None
    if station_output_cfg["enabled"]:
        stage_start = time.perf_counter()
        from preprocess.station_locator import locate_stations

        logger.info(f"Locating {len(station_output_cfg['stations'])} station(s)...")
        station_loc_result = locate_stations(
            station_output_cfg["stations"], coords, vp, vs, density, N, is_pml=is_pml
        )
        logger.info(
            f"  Located {station_loc_result['n_stations']} station(s), "
            f"{station_loc_result['n_strain_entries']} strain entry/entries"
        )
        _profile_record(profile, "station_location", stage_start)

    # ── Step 7: STF ──
    stage_start = time.perf_counter()
    logger.info("Evaluating STF...")
    try:
        from preprocess.stf_evaluator import evaluate_stf

        stf_t, stf_values = evaluate_stf(config.stf_func, solver_dt, nsteps)
    except ImportError:
        stf_t = np.arange(nsteps) * solver_dt
        stf_values = np.array([config.stf_func(t) for t in stf_t])
    _profile_record(profile, "stf_evaluation", stage_start)

    # ── Step 8: Partition ──
    stage_start = time.perf_counter()
    n_ranks = int(config.n_ranks)
    logger.info(f"Partitioning into {n_ranks} ranks...")
    from preprocess.partition import partition

    partition_result = partition(topology, n_gll, n_ranks, model_path=model_path)
    _profile_record(profile, "partition", stage_start)

    # ── Step 9: Recording map ──
    stage_start = time.perf_counter()
    logger.info("Building recording map...")
    try:
        from preprocess.recording_map import build_recording_map

        rd_max = float(config.record_depth_max_m)
        element_to_rank = partition_result.get("element_to_rank") if partition_result else None
        per_rank = partition_result.get("per_rank") if partition_result else None
        global_cell2global_node = (
            partition_result.get("global_cell2global_node") if partition_result else None
        )
        rec_map = build_recording_map(
            topology,
            domain_bounds,
            is_pml,
            rd_max,
            global_cell2global_node=global_cell2global_node,
            gll_node_coords=coords,
            element_to_rank=element_to_rank,
            per_rank=per_rank,
        )
        logger.info(f"  record_depth_actual_m={rec_map['record_depth_actual_m']}")
    except ImportError:
        rec_map = None
        logger.info("  recording_map.py not available — skipping")
    _profile_record(profile, "recording_map", stage_start)

    # ── Step 10: Write outputs ──
    stage_start = time.perf_counter()
    fields = {
        "coords": coords,
        "jacobian": jacobian,
        "dxi_dx": dxi_dx,
        "mass": mass,
        "vp": vp,
        "vs": vs,
        "density": density,
        "lambda": lam,
        "mu": mu,
        "is_pml": is_pml,
        "damping": damping,
    }
    fields.update(cpml_params)
    _profile_record(profile, "field_assembly", stage_start)

    # Add attenuation before model and partition files are written.
    stage_start = time.perf_counter()
    write_attenuation_if_configured(model_path, config, n_cell, n_gll, logger, fields)
    _profile_record(profile, "attenuation", stage_start)

    stage_start = time.perf_counter()
    tile_config = {
        "nx_elements": int(config.nx_elements),
        "ny_elements": int(config.ny_elements),
        "pml_xmin": int(config.pml_thickness.get("xmin", 0)),
        "pml_xmax": int(config.pml_thickness.get("xmax", 0)),
        "pml_ymin": int(config.pml_thickness.get("ymin", 0)),
        "pml_ymax": int(config.pml_thickness.get("ymax", 0)),
        "tilex_elements": list(config.tilex_elements),
        "tiley_elements": list(config.tiley_elements),
        "domain_bounds": domain_bounds,
        "record_depth_actual_m": rec_map.get("record_depth_actual_m", 0.0) if rec_map else 0.0,
    }
    _profile_record(profile, "tile_config", stage_start)

    logger.info(f"Writing model to: {model_path}")
    stage_start = time.perf_counter()
    from preprocess.model_writer import write_model

    write_model(
        model_path,
        topology,
        fields,
        boundary_tag,
        domain_bounds,
        partition_result,
        recording_map=rec_map,
        tile_config=tile_config,
    )
    model_write_s = time.perf_counter() - stage_start
    logger.info(f"  model write: {model_write_s:.2f}s")
    _profile_record(profile, "model_write", stage_start)

    config_h5 = os.path.join(os.path.dirname(model_path), "config.h5")
    logger.info(f"Writing config to: {config_h5}")
    stage_start = time.perf_counter()
    from preprocess.config_writer import write_config

    write_config(
        config_h5,
        config,
        domain_bounds,
        stf_t,
        stf_values,
        source_xyz_arr,
        source_loc_result=src_result,
        solver_dt=solver_dt,
        snapshot_stride=snapshot_stride,
        nsteps=nsteps,
        recording_map=rec_map,
        wavefield_output_cfg=wavefield_output_cfg,
        wavefield_stride=wavefield_stride,
        station_output_cfg=station_output_cfg,
        station_stride=station_stride,
        station_loc_result=station_loc_result,
    )
    config_write_s = time.perf_counter() - stage_start
    logger.info(f"  config write: {config_write_s:.2f}s")
    _profile_record(profile, "config_write", stage_start)

    elapsed = time.perf_counter() - start
    logger.info(f"Done in {elapsed:.1f}s")
    _profile_report(profile, elapsed)


if __name__ == "__main__":
    main()
