"""Non-uniform stretched mesh with asymmetric C-PML widths and long-time stability check.

Exercises rectilinear non-uniform element spacing and distinct per-face PML
layer counts/physical widths:
  x: 4 stretched xmin (5000 m) + 10 uniform (10000 m) + 6 stretched xmax (5900 m) = 20900 m
  y: 5 stretched ymin (6100 m) + 10 uniform (10000 m) + 5 uniform ymax (5000 m)   = 21100 m
  z: 4 stretched zmin (5000 m) + 10 uniform (10000 m) + 6 stretched zmax (5900 m) = 20900 m
"""

import numpy as np

title = "cpml_nonuniform"

_X_SIZES = (
    [1530.0, 1320.0, 1150.0, 1000.0]
    + [1000.0] * 10
    + [800.0, 850.0, 900.0, 1000.0, 1100.0, 1250.0]
)
_Y_SIZES = [1460.0, 1330.0, 1210.0, 1100.0, 1000.0] + [1000.0] * 10 + [1000.0] * 5
_Z_SIZES = list(_X_SIZES)

x_edges = np.concatenate([[0.0], np.cumsum(_X_SIZES)])
y_edges = np.concatenate([[0.0], np.cumsum(_Y_SIZES)])
z_edges = np.concatenate([[0.0], np.cumsum(_Z_SIZES)])

nx_elements = len(_X_SIZES)
ny_elements = len(_Y_SIZES)
nz_elements = len(_Z_SIZES)
lx = float(x_edges[-1])
ly = float(y_edges[-1])
lz = float(z_edges[-1])

EXPECTED_PML_WIDTHS = {
    "xmin": 5000.0,
    "xmax": 5900.0,
    "ymin": 6100.0,
    "ymax": 5000.0,
    "zmin": 5000.0,
    "zmax": 5900.0,
}

polynomial_order = 4

output_dt_s = 0.01
total_duration_s = 20.0
cfl_safety = 0.5
log_stride = 200
restart_dt_s = 0.0

snapshot_precision = "float64"
storage_limit_gb = 200.0
n_ranks = 2

pml_thickness = {"xmin": 4, "xmax": 6, "ymin": 5, "ymax": 5, "zmin": 4, "zmax": 6}

source_x_m = 10250.0
source_y_m = 11350.0
source_z_m = 10250.0
source_force_vector = [0.6, 0.3, 0.7]
source_force_amplitude_n = 1.0e18
f0_for_pml_hz = 1.0

wavefield_output = {
    "enabled": False,
    "fields": ["displacement"],
    "dt_s": 2.0,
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
        {"name": "NEAR_XMIN", "x_m": 6750.0, "y_m": 11350.0, "z_m": 10250.0},
        {"name": "NEAR_XMAX", "x_m": 13250.0, "y_m": 11350.0, "z_m": 10250.0},
        {"name": "NEAR_YMIN", "x_m": 10250.0, "y_m": 7850.0, "z_m": 10250.0},
        {"name": "NEAR_YMAX", "x_m": 10250.0, "y_m": 14350.0, "z_m": 10250.0},
        {"name": "NEAR_ZMIN", "x_m": 10250.0, "y_m": 11350.0, "z_m": 6750.0},
        {"name": "CORNER", "x_m": 13000.0, "y_m": 14000.0, "z_m": 13000.0},
    ],
}


def stf_func(time_s):
    """One-hertz Ricker point-force history centered at 2.0 s."""
    frequency_hz = 1.0
    peak_time_s = 2.0
    phase = np.pi * frequency_hz * (time_s - peak_time_s)
    return source_force_amplitude_n * (1.0 - 2.0 * phase**2) * np.exp(-(phase**2))


def vp_m_s(x_m, y_m, z_m):
    return 5000.0


def vs_m_s(x_m, y_m, z_m):
    return 3000.0


def density_kg_m3(x_m, y_m, z_m):
    return 2700.0
