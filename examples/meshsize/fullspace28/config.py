"""Mesh-size study case: fullspace28 — homogeneous elastic full-space.

Part of examples/meshsize: five grids (18/20/22/24/28 elements per axis) with
IDENTICAL physics except the grid. Domain 18 km³, Ricker f0=1 Hz (t0=2 s),
8 s at dt=0.01, N=4, vp=5000 / vs=3000 / rho=2700, point force source at
(9375, 9375, 9375) m in every case. All 6 faces PML (~1.0 λp in meters).

Mesh: regular hexahedral, 28×28×28 = 21952 elements, 643 m (4.7 elem/λs, 7.8 elem/λp), PML 8 = 5.14 km
Source: point force at (9375, 9375, 9375) m (identical in all five cases)
"""

import numpy as np

# ── Simulation identity ───────
title = "fullspace_meshsize_28"

# ── Mesh dimensions ───────
nx_elements = 28
ny_elements = 28
nz_elements = 28
lx = 18000.0
ly = 18000.0
lz = 18000.0

# ── SEM discretization ───
polynomial_order = 4  # N=4 → 5 GLL nodes/axis

# ── Time stepping ───────
output_dt_s = 0.01
total_duration_s = 8.0
cfl_safety = 0.5
log_stride = 100
restart_dt_s = 0.5

# ── I/O ───
snapshot_precision = "float32"
storage_limit_gb = 20.0

wavefield_output = {
    "enabled": True,
    "fields": ["displacement", "strain"],
    "dt_s": output_dt_s,
    "precision": snapshot_precision,
    "include_pml": False,
}

# ── Parallelism ───
n_ranks = 16

# ── Boundary conditions ───
# All 6 faces have PML → absorbing on all sides (full-space)
pml_thickness = {
    "xmin": 8,
    "xmax": 8,
    "ymin": 8,
    "ymax": 8,
    "zmin": 8,  # PML on bottom (no free surface!)
    "zmax": 8,  # PML on top
}

# ── Source (identical in every meshsize case) ───
# (9375, 9375, 9375) m — inside every element (never on a GLL node) of every
# of the 18³/20³/22³/24³ grids, so the source is bit-identical across cases.
source_x_m = 9375.0
source_y_m = 9375.0
source_z_m = 9375.0
source_force_vector = [0.6, 0.3, 0.7]

source_force_amplitude_n = 1.0e20
f0_for_pml_hz = 1.0


# ── Source time function (callable) ───
def stf_func(t_s):
    """Ricker wavelet (second derivative of Gaussian).

    f0=1.0 Hz, t0=2.0 s.
    """
    f0_hz = 1.0
    t0_s = 2.0
    a = np.pi * f0_hz * (t_s - t0_s)
    return source_force_amplitude_n * (1.0 - 2.0 * a**2) * np.exp(-(a**2))


# ── Material model (callables) ───
def vp_m_s(x_m, y_m, z_m):
    return 5000.0


def vs_m_s(x_m, y_m, z_m):
    return 3000.0


def density_kg_m3(x_m, y_m, z_m):
    return 2700.0


# ── SLS attenuation (viscoelastic parameters) ───
# The preprocessor auto-injects these into model.h5 (field/cell/tau_*).
# Q→∞ (elastic limit): visco output is bit-identical to elastic.
q_mu = 1.0e9
q_kappa = 1.0e9
n_sls = 3
