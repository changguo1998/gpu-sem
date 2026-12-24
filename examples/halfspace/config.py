"""Half-space simulation configuration.

This config defines a homogeneous elastic half-space:
  - Free surface at z=0
  - Absorbing boundaries on the 5 other sides (perfectly matched layers)
  - A Ricker wavelet (second derivative of Gaussian) point force buried at 278 m

Domain: 10 km × 10 km × 5 km (x, y, z)
Material: Vp=5000 m/s, Vs=3000 m/s, density=2700 kg/m³ (granite-like)
Mesh: regular hexahedral, 22×22×11 = 5324 elements (read by mesh_gen.py via import)

Run with:
    cp this_file /path/to/workdir/config.py
    cd /path/to/workdir
    python -m preprocess

(Preprocess reads model.h5 + config.py from the current working directory.)
"""

import numpy as np

# ── Simulation identity ───────
title = "halfspace_example"

# ── Mesh dimensions ───────
nx_elements = 22  # Elements in x
ny_elements = 22  # Elements in y
nz_elements = 11  # Elements in z
lx = 10000.0  # Domain length x [m]
ly = 10000.0  # Domain length y [m]
lz = 5000.0  # Domain length z [m]

# ── SEM discretization ───
polynomial_order = 4  # GLL quadrature order (N=4 → 5 GLL nodes/axis)

# ── Time stepping ───────
output_dt_s = 0.01  # Desired snapshot interval [s]
total_duration_s = 5.0  # Total simulation duration [s]
cfl_safety = 0.5  # SPECFEM3D suggested Courant safety factor
log_stride = 100  # Progress-report interval in solver steps (1 = every step)
restart_dt_s = 0.5  # Restart checkpoint interval [s] (0 = disable)

# ── I/O ───
snapshot_precision = "float32"  # "float32" or "float64" for outputs
storage_limit_gb = 10.0  # Warn if estimated output exceeds this

# ── Parallelism ───
n_ranks = 16  # Number of MPI ranks (METIS partition)

# ── Boundary conditions ───
# PML thickness in elements on each face. zmin=0: free surface, zmax=3: PML
pml_thickness = {
    "xmin": 3,
    "xmax": 3,
    "ymin": 3,
    "ymax": 3,
    "zmin": 0,
    "zmax": 3,  # free surface at z=0
}

# ── Source ───
# Point force at center of domain
# source_z_m=None -> free surface (zmin); float -> buried source
# The original physical source position is retained for grid comparison. It
# remains inside an element rather than on a shared face, edge, or corner.
source_x_m = 5278.0
source_y_m = 5278.0
source_z_m = 278.0  # Buried at 278 m depth
source_force_vector = [0.6, 0.3, 0.7]

# Output configuration (Stage 2+ configurable wavefield & station outputs)
wavefield_output = {
    "enabled": True,
    "fields": ["displacement", "strain"],
    "dt_s": output_dt_s,
    "precision": snapshot_precision,
    "include_pml": False,
}

station_output = {
    "enabled": True,
    "fields": ["displacement", "velocity", "acceleration", "strain"],
    "dt_s": output_dt_s,
    "precision": snapshot_precision,
    "stations": [
        {"name": "P01", "x_m": source_x_m + 500.0, "y_m": source_y_m, "z_m": 0.0},
        {"name": "P02", "x_m": source_x_m + 1000.0, "y_m": source_y_m, "z_m": 0.0},
        {"name": "P03", "x_m": source_x_m + 1500.0, "y_m": source_y_m, "z_m": 0.0},
        {"name": "P04", "x_m": source_x_m - 500.0, "y_m": source_y_m, "z_m": 0.0},
        {"name": "P05", "x_m": source_x_m - 1000.0, "y_m": source_y_m, "z_m": 0.0},
        {"name": "P06", "x_m": source_x_m - 1500.0, "y_m": source_y_m, "z_m": 0.0},
        {"name": "P07", "x_m": source_x_m, "y_m": source_y_m + 1000.0, "z_m": 0.0},
        {"name": "P08", "x_m": source_x_m, "y_m": source_y_m - 1000.0, "z_m": 0.0},
        {
            "name": "P09",
            "x_m": source_x_m + 1000.0 / float(np.sqrt(2.0)),
            "y_m": source_y_m + 1000.0 / float(np.sqrt(2.0)),
            "z_m": 0.0,
        },
        {
            "name": "P10",
            "x_m": source_x_m - 1000.0 / float(np.sqrt(2.0)),
            "y_m": source_y_m - 1000.0 / float(np.sqrt(2.0)),
            "z_m": 0.0,
        },
    ],
}

# Source force amplitude [N]. STF returns force in Newtons; multiply the
# dimensionless Ricker wavelet by this amplitude. Larger amplitude lifts
# the Green's function values away from the float32 denormal zone (<1e-38),
# reducing truncation error in float32 snapshot storage.
source_force_amplitude_n = 1.0e20

# Dominant source frequency for C-PML damping profile computation (Hz).
# Should match the Ricker peak frequency in stf_func.
f0_for_pml_hz = 1.0


# ── Source time function (callable) ───
def stf_func(t_s):
    """Ricker wavelet (second derivative of Gaussian) scaled to source force [N].

    Peak frequency f0=1 Hz, peak time t0=1.0 s.
    Returns force amplitude in Newtons (dimensionless Ricker × source_force_amplitude_n).
    """
    f0_hz = 1.0
    t0_s = 1.0
    a = np.pi * f0_hz * (t_s - t0_s)
    return source_force_amplitude_n * (1.0 - 2.0 * a**2) * np.exp(-(a**2))


# ── Material model (callables) ───
def vp_m_s(x_m, y_m, z_m):
    """P-wave velocity [m/s]."""
    return 5000.0


def vs_m_s(x_m, y_m, z_m):
    """S-wave velocity [m/s]."""
    return 3000.0


def density_kg_m3(x_m, y_m, z_m):
    """Density [kg/m³]."""
    return 2700.0


# ── SLS attenuation (viscoelastic parameters) ───
# The preprocessor auto-injects these into model.h5 (field/cell/tau_*), so the
# solver detects attenuation and exercises the SLS code path. Solver N_SLS is
# fixed at 3 (forward/share/include/sem/attenuation.hpp). With Q→∞ (elastic
# limit, the default below) visco output is bit-identical to elastic; set a
# finite Q (e.g. 100.0) for real physical attenuation.
q_mu = 1.0e9  # Shear quality factor (→∞ → elastic limit)
q_kappa = 1.0e9  # Bulk quality factor (→∞ → elastic limit)
n_sls = 3  # Number of SLS mechanisms (must match solver N_SLS=3)
