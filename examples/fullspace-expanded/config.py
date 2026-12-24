"""Matched-resolution expanded homogeneous full-space diagnostic model.

The 18, 28 and 40 km boxes share 1 km elements, five absorbing layers
per face and the same source offset from the box centre. Compare at
fixed source-relative coordinates and times to isolate boundary returns.
The mesh-size study separately varies spatial resolution.
"""

import numpy as np

title = "fullspace_expanded_28cube"

nx_elements = 28
ny_elements = 28
nz_elements = 28
lx = 28000.0
ly = 28000.0
lz = 28000.0

polynomial_order = 4

output_dt_s = 0.05
total_duration_s = 8.0
cfl_safety = 0.5
log_stride = 100
restart_dt_s = 0.5

snapshot_precision = "float32"
storage_limit_gb = 300.0

n_ranks = 16

pml_thickness = {"xmin": 5, "xmax": 5, "ymin": 5, "ymax": 5, "zmin": 5, "zmax": 5}

# Half an element from the domain centre avoids an element interface.
source_x_m = 14500.0
source_y_m = 14500.0
source_z_m = 14500.0
source_force_vector = [0.6, 0.3, 0.7]

wavefield_output = {
    "enabled": True,
    "fields": ["displacement", "strain"],
    "dt_s": output_dt_s,
    "precision": snapshot_precision,
    "include_pml": False,
}

source_force_amplitude_n = 1.0e20
f0_for_pml_hz = 1.0


def stf_func(t_s):
    """Return the 1 Hz Ricker source time function."""
    f0_hz = 1.0
    t0_s = 2.0
    phase = np.pi * f0_hz * (t_s - t0_s)
    return source_force_amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))


def vp_m_s(x_m, y_m, z_m):
    return 5000.0


def vs_m_s(x_m, y_m, z_m):
    return 3000.0


def density_kg_m3(x_m, y_m, z_m):
    return 2700.0


q_mu = 1.0e9
q_kappa = 1.0e9
n_sls = 3
