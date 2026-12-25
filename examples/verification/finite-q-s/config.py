"""Finite-Q analytical propagation validation configuration.

The transverse y-force is sampled on the +x ray at one and two S wavelengths.
Q_mu=20 makes attenuation and dispersion measurable in a 4.4 s run, while
Q_kappa uses the exact elastic sentinel to isolate the shear response.
Keep the physical transverse width at 12 km to limit boundary reflections.
"""

import numpy as np

title = "finite_q_s"

nx_elements = 26
ny_elements = 22
nz_elements = 22
lx = 26000.0
ly = 22000.0
lz = 22000.0
polynomial_order = 4

output_dt_s = 0.08
total_duration_s = 4.4
cfl_safety = 0.5
log_stride = 100
restart_dt_s = 0.0

snapshot_precision = "float64"
storage_limit_gb = 200.0
n_ranks = 2

pml_thickness = {"xmin": 5, "xmax": 5, "ymin": 5, "ymax": 5, "zmin": 5, "zmax": 5}

source_x_m = 9500.0
source_y_m = 11000.0
source_z_m = 11000.0
source_force_vector = [0.0, 1.0, 0.0]
source_force_amplitude_n = 1.0e18
f0_for_pml_hz = 1.0

wavefield_output = {
    "enabled": False,
    "fields": ["displacement"],
    "dt_s": output_dt_s,
    "precision": snapshot_precision,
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
    ],
}

q_mu = 20.0
q_kappa = 1.0e9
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
