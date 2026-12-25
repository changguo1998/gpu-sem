"""Coupled finite-(Q_mu, Q_kappa) viscoelastic propagation verification.

An oblique 3D point force [0.8, 0.6, 0.0] simultaneously excites P and S waves
in a homogeneous medium with finite Q_mu = 25 and Q_kappa = 35. High-resolution
float64 station traces capture all 8 fields at one and two S and P wavelengths.
"""

import numpy as np

title = "finite_q_coupled"

nx_elements = 30
ny_elements = 22
nz_elements = 22
lx = 30000.0
ly = 22000.0
lz = 22000.0
polynomial_order = 4

output_dt_s = 0.01
total_duration_s = 5.5
cfl_safety = 0.5
log_stride = 100
restart_dt_s = 0.0

snapshot_precision = "float64"
storage_limit_gb = 200.0
n_ranks = 2

pml_thickness = {"xmin": 5, "xmax": 5, "ymin": 5, "ymax": 5, "zmin": 5, "zmax": 5}

source_x_m = 9500.0
source_y_m = 11500.0
source_z_m = 11500.0
source_force_vector = [0.8, 0.6, 0.0]
source_force_amplitude_n = 1.0e18
f0_for_pml_hz = 1.0

wavefield_output = {
    "enabled": False,
    "fields": ["displacement"],
    "dt_s": 0.5,
    "precision": "float64",
    "include_pml": False,
}

station_output = {
    "enabled": True,
    "fields": [
        "displacement",
        "velocity",
        "acceleration",
        "strain",
        "stress",
        "rotation",
        "divergence",
        "pressure",
    ],
    "dt_s": 0.01,
    "precision": "float64",
    "stations": [
        {"name": "S_NEAR", "x_m": source_x_m + 3000.0, "y_m": source_y_m, "z_m": source_z_m},
        {"name": "S_FAR", "x_m": source_x_m + 6000.0, "y_m": source_y_m, "z_m": source_z_m},
        {"name": "P_NEAR", "x_m": source_x_m + 5000.0, "y_m": source_y_m, "z_m": source_z_m},
        {"name": "P_FAR", "x_m": source_x_m + 10000.0, "y_m": source_y_m, "z_m": source_z_m},
    ],
}

q_mu = 25.0
q_kappa = 35.0
attenuation_reference_frequency_hz = 1.0
n_sls = 3


def stf_func(time_s):
    """One-hertz Ricker point-force history centered at 1.2 s."""
    frequency_hz = 1.0
    peak_time_s = 1.2
    phase = np.pi * frequency_hz * (time_s - peak_time_s)
    return source_force_amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))


def vp_m_s(x_m, y_m, z_m):
    return 5000.0


def vs_m_s(x_m, y_m, z_m):
    return 3000.0


def density_kg_m3(x_m, y_m, z_m):
    return 2700.0
