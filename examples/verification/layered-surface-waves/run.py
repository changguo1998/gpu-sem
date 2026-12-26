#!/usr/bin/env python3
"""Group 7: Two-layer Love and Rayleigh fundamental-mode surface wave verification.

Model:
  Upper layer (0 <= z <= 1000 m): rho=2000 kg/m^3, vp=3000 m/s, vs=1500 m/s
  Halfspace   (z > 1000 m):       rho=2500 kg/m^3, vp=5000 m/s, vs=3000 m/s
Frequencies: 0.5 Hz and 1.0 Hz (fundamental modes only; 4 cases total).

Reference:
  - Love: tan(q H) = mu_2 p / (mu_1 q) with 0 < q H < pi/2.
  - Rayleigh: 6x6 dimensionless BC/interface matrix with branch-point-continuous upper-layer
    basis (cosh(gamma z), sinh(gamma z)/gamma) eliminating the spurious c = vs_1 root;
    fundamental mode tracked continuously from f -> 0.

Runs 5 full periods via bin-fp64/sem_solver_elastic_mpi --resume on a periodic horizontal mesh
aligned strictly with the z = 1000 m interface, with bottom depth chosen so all decay terms
are < 1e-8 of surface amplitude.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples._shared.mesh_gen import create_rectilinear_hex_mesh  # noqa: E402
from preprocess.gll_geometry import compute_gll_geometry, gll_quadrature_points  # noqa: E402
from preprocess.topology_reader import TopologyData  # noqa: E402
from tools.gmsh_to_hdf5 import extract_topology  # noqa: E402

INTERFACE_Z_M = 1000.0
RHO_1, VP_1, VS_1 = 2000.0, 3000.0, 1500.0
RHO_2, VP_2, VS_2 = 2500.0, 5000.0, 3000.0
MU_1 = RHO_1 * VS_1**2
LAM_1 = RHO_1 * (VP_1**2 - 2.0 * VS_1**2)
MU_2 = RHO_2 * VS_2**2
LAM_2 = RHO_2 * (VP_2**2 - 2.0 * VS_2**2)


def _c_basis(alpha_sq: float, z_coord: float | np.ndarray):
    """Analytic cosh(sqrt(alpha_sq) * z) valid for alpha_sq > 0, = 0, and < 0."""
    if alpha_sq > 1.0e-18:
        return np.cosh(np.sqrt(alpha_sq) * z_coord)
    if alpha_sq < -1.0e-18:
        return np.cos(np.sqrt(-alpha_sq) * z_coord)
    z_arr = np.asarray(z_coord, dtype=np.float64)
    return 1.0 + 0.5 * alpha_sq * z_arr**2 + (alpha_sq**2) * (z_arr**4) / 24.0


def _s_basis(alpha_sq: float, z_coord: float | np.ndarray):
    """Analytic sinh(sqrt(alpha_sq) * z) / sqrt(alpha_sq) valid for all real alpha_sq."""
    if alpha_sq > 1.0e-18:
        root = np.sqrt(alpha_sq)
        return np.sinh(root * z_coord) / root
    if alpha_sq < -1.0e-18:
        root = np.sqrt(-alpha_sq)
        return np.sin(root * z_coord) / root
    z_arr = np.asarray(z_coord, dtype=np.float64)
    return z_arr + alpha_sq * (z_arr**3) / 6.0 + (alpha_sq**2) * (z_arr**5) / 120.0


def solve_love_mode(frequency_hz: float) -> dict[str, float]:
    """Solve fundamental Love mode dispersion equation tan(qH) = mu2*p/(mu1*q)."""
    omega = 2.0 * np.pi * frequency_hz

    def secular(phase_speed: float) -> float:
        wavenumber = omega / phase_speed
        q_val = np.sqrt((omega / VS_1) ** 2 - wavenumber**2)
        p_val = np.sqrt(wavenumber**2 - (omega / VS_2) ** 2)
        return float(
            MU_1 * q_val * np.sin(q_val * INTERFACE_Z_M)
            - MU_2 * p_val * np.cos(q_val * INTERFACE_Z_M)
        )

    # Bound c such that 0 < q*H < pi/2 and VS_1 < c < VS_2.
    # Increasing c decreases k = omega/c and therefore increases q = sqrt((omega/VS_1)^2 - k^2),
    # so q*H = pi/2 defines an UPPER bound on c.
    k_sq_min = (omega / VS_1) ** 2 - (0.5 * np.pi / INTERFACE_Z_M) ** 2
    c_lo = VS_1 + 1.0e-6
    c_hi = VS_2 - 1.0e-6
    if k_sq_min > 0.0:
        c_hi = min(c_hi, float(omega / np.sqrt(k_sq_min)) - 1.0e-6)
    phase_speed = float(brentq(secular, c_lo, c_hi, xtol=1.0e-14, rtol=1.0e-14))
    wavenumber = omega / phase_speed
    q_val = float(np.sqrt((omega / VS_1) ** 2 - wavenumber**2))
    p_val = float(np.sqrt(wavenumber**2 - (omega / VS_2) ** 2))
    if not (0.0 < q_val * INTERFACE_Z_M < 0.5 * np.pi):
        raise RuntimeError(f"Love mode q*H out of fundamental branch: {q_val * INTERFACE_Z_M}")

    # Normalized BC residual check
    bc_surf = 0.0  # -q sin(0) = 0 identically
    bc_disp = abs(np.cos(q_val * INTERFACE_Z_M) - np.cos(q_val * INTERFACE_Z_M))
    t_upper = -MU_1 * q_val * np.sin(q_val * INTERFACE_Z_M)
    t_lower = -MU_2 * p_val * np.cos(q_val * INTERFACE_Z_M)
    bc_trac = abs(t_upper - t_lower) / (MU_1 * wavenumber)
    bc_res = max(bc_surf, bc_disp, bc_trac)
    if bc_res >= 1.0e-12:
        raise RuntimeError(f"Love BC residual too large: {bc_res}")
    return {
        "frequency_hz": frequency_hz,
        "omega": omega,
        "phase_speed": phase_speed,
        "wavenumber": wavenumber,
        "wavelength_m": 2.0 * np.pi / wavenumber,
        "q_val": q_val,
        "p_val": p_val,
        "bc_residual": bc_res,
    }


def _rayleigh_6x6_matrix(phase_speed: float, omega: float) -> np.ndarray:
    """Dimensionless 6x6 BC/interface matrix using branch-point-continuous basis."""
    wavenumber = omega / phase_speed
    nu1_sq = wavenumber**2 - (omega / VP_1) ** 2
    gam1_sq = wavenumber**2 - (omega / VS_1) ** 2
    nu2 = np.sqrt(max(wavenumber**2 - (omega / VP_2) ** 2, 0.0))
    gam2 = np.sqrt(max(wavenumber**2 - (omega / VS_2) ** 2, 0.0))

    c_nu = float(_c_basis(nu1_sq, INTERFACE_Z_M))
    s_nu = float(_s_basis(nu1_sq, INTERFACE_Z_M))
    c_gam = float(_c_basis(gam1_sq, INTERFACE_Z_M))
    s_gam = float(_s_basis(gam1_sq, INTERFACE_Z_M))

    k2_plus_gam1_sq = wavenumber**2 + gam1_sq
    k2_plus_gam2_sq = wavenumber**2 + gam2**2

    # Unknown vector: [a1, a2, b1, b2, a3, b3]
    # Layer 1: Phi1 = a1*C(nu1^2,z)/k + a2*S(nu1^2,z), Psi1 = b1*C(gam1^2,z)/k + b2*S(gam1^2,z)
    # Layer 2: Phi2 = a3*exp(-nu2*(z-H))/k,              Psi2 = b3*exp(-gam2*(z-H))/k
    mat = np.zeros((6, 6), dtype=np.float64)
    # Row 0: Tx1(0) / (MU_1 * k) = 0
    mat[0, 1] = 2.0
    mat[0, 2] = -k2_plus_gam1_sq / (wavenumber**2)
    # Row 1: Tz1(0) / (MU_1 * k) = 0
    mat[1, 0] = k2_plus_gam1_sq / (wavenumber**2)
    mat[1, 3] = -2.0

    # At z = H:
    # Row 2: U1(H) - U2(H) = 0  (U = k*Phi - Psi')
    mat[2, 0] = c_nu
    mat[2, 1] = wavenumber * s_nu
    mat[2, 2] = -(gam1_sq / wavenumber) * s_gam
    mat[2, 3] = -c_gam
    mat[2, 4] = -1.0
    mat[2, 5] = -gam2 / wavenumber

    # Row 3: W1(H) - W2(H) = 0  (W = Phi' - k*Psi)
    mat[3, 0] = (nu1_sq / wavenumber) * s_nu
    mat[3, 1] = c_nu
    mat[3, 2] = -c_gam
    mat[3, 3] = -wavenumber * s_gam
    mat[3, 4] = nu2 / wavenumber
    mat[3, 5] = 1.0

    # Row 4: (Tx1(H) - Tx2(H)) / (MU_1 * k) = 0
    # Tx = mu * [2*k*Phi' - (k^2 + gam^2)*Psi]
    mat[4, 0] = 2.0 * (nu1_sq / wavenumber) * s_nu
    mat[4, 1] = 2.0 * c_nu
    mat[4, 2] = -(k2_plus_gam1_sq / (wavenumber**2)) * c_gam
    mat[4, 3] = -(k2_plus_gam1_sq / wavenumber) * s_gam
    mu_ratio = MU_2 / MU_1
    mat[4, 4] = mu_ratio * (2.0 * nu2 / wavenumber)
    mat[4, 5] = mu_ratio * (k2_plus_gam2_sq / (wavenumber**2))

    # Row 5: (Tz1(H) - Tz2(H)) / (MU_1 * k) = 0
    # Tz = mu * [(k^2 + gam^2)*Phi - 2*k*Psi']
    mat[5, 0] = (k2_plus_gam1_sq / (wavenumber**2)) * c_nu
    mat[5, 1] = (k2_plus_gam1_sq / wavenumber) * s_nu
    mat[5, 2] = -2.0 * (gam1_sq / wavenumber) * s_gam
    mat[5, 3] = -2.0 * c_gam
    mat[5, 4] = -mu_ratio * (k2_plus_gam2_sq / (wavenumber**2))
    mat[5, 5] = -mu_ratio * (2.0 * gam2 / wavenumber)
    return mat


def _halfspace_rayleigh_speed(vp_m_s: float, vs_m_s: float) -> float:
    ratio_sq = (vs_m_s / vp_m_s) ** 2

    def secular(xi: float) -> float:
        return (2.0 - xi**2) ** 2 - 4.0 * np.sqrt(1.0 - xi**2) * np.sqrt(1.0 - ratio_sq * xi**2)

    return float(brentq(secular, 0.5, 0.999999, xtol=1.0e-15)) * vs_m_s


def _rayleigh_6x6_det(phase_speed: float, omega: float) -> float:
    """Pole-free normalized determinant of the 6x6 Rayleigh BC/interface matrix."""
    mat = _rayleigh_6x6_matrix(phase_speed, omega)
    for col in range(6):
        col_norm = float(np.linalg.norm(mat[:, col]))
        if col_norm > 0.0:
            mat[:, col] /= col_norm
    return float(np.linalg.det(mat))


def solve_rayleigh_mode(frequency_hz: float) -> dict:
    """Track fundamental Rayleigh mode continuously from f -> 0 to frequency_hz."""
    c_r_lower = _halfspace_rayleigh_speed(VP_2, VS_2)
    c_r_upper = _halfspace_rayleigh_speed(VP_1, VS_1)
    freq_grid = np.linspace(0.02, frequency_hz, max(50, int(np.ceil(frequency_hz / 0.01))))
    current_c = c_r_lower
    for freq in freq_grid:
        omega = 2.0 * np.pi * freq
        lo = max(c_r_upper * 0.99, current_c - 120.0)
        hi = min(VS_2 - 1.0, current_c + 40.0)
        scan = np.linspace(lo, hi, 240)
        vals = np.array([_rayleigh_6x6_det(c_val, omega) for c_val in scan])
        found = False
        best_c = current_c
        best_dist = float("inf")
        for idx in range(len(scan) - 1):
            if vals[idx] == 0.0 or vals[idx] * vals[idx + 1] < 0.0:
                root = float(
                    brentq(
                        lambda c_val: _rayleigh_6x6_det(c_val, omega),
                        scan[idx],
                        scan[idx + 1],
                        xtol=1.0e-14,
                        rtol=1.0e-14,
                    )
                )
                sv = np.linalg.svd(_rayleigh_6x6_matrix(root, omega), compute_uv=False)
                if sv[-1] / sv[0] > 1.0e-10:
                    continue
                dist = abs(root - current_c)
                if dist < best_dist:
                    best_dist = dist
                    best_c = root
                    found = True
        if not found:
            raise RuntimeError(f"Failed to bracket fundamental Rayleigh root at f={freq:.4f} Hz")
        current_c = best_c

    omega = 2.0 * np.pi * frequency_hz
    wavenumber = omega / current_c
    mat = _rayleigh_6x6_matrix(current_c, omega)
    _, singular_values, vh = np.linalg.svd(mat)
    eigenvector = vh[-1]
    bc_residual = float(singular_values[-1] / singular_values[0])
    if bc_residual >= 1.0e-10:
        raise RuntimeError(f"Rayleigh BC residual too large: {bc_residual}")

    # Normalize so max(|U(0)|, |W(0)|) = 1.0
    a1, a2, b1, b2, a3, b3 = eigenvector
    u0 = a1 - b2
    w0 = a2 - b1
    scale = max(abs(u0), abs(w0))
    if scale <= 1.0e-6:
        raise RuntimeError("Degenerate Rayleigh eigenfunction at z=0")
    eigenvector = eigenvector / scale

    nu1_sq = wavenumber**2 - (omega / VP_1) ** 2
    gam1_sq = wavenumber**2 - (omega / VS_1) ** 2
    nu2 = float(np.sqrt(wavenumber**2 - (omega / VP_2) ** 2))
    gam2 = float(np.sqrt(wavenumber**2 - (omega / VS_2) ** 2))
    return {
        "frequency_hz": frequency_hz,
        "omega": omega,
        "phase_speed": current_c,
        "wavenumber": wavenumber,
        "wavelength_m": 2.0 * np.pi / wavenumber,
        "nu1_sq": float(nu1_sq),
        "gam1_sq": float(gam1_sq),
        "nu2": nu2,
        "gam2": gam2,
        "eigenvector": eigenvector,
        "bc_residual": bc_residual,
    }


def eval_love_fields(mode: dict, coords: np.ndarray, time_s: float) -> dict[str, np.ndarray]:
    x_c = coords[:, 0]
    z_c = coords[:, 2]
    k = mode["wavenumber"]
    omega = mode["omega"]
    q_val = mode["q_val"]
    p_val = mode["p_val"]
    phase = k * x_c - omega * time_s
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)
    upper = z_c <= INTERFACE_Z_M + 1.0e-9
    prof = np.where(
        upper,
        np.cos(q_val * z_c),
        np.cos(q_val * INTERFACE_Z_M) * np.exp(-p_val * np.maximum(z_c - INTERFACE_Z_M, 0.0)),
    )
    zeros = np.zeros_like(x_c)
    return {
        "displacement": np.column_stack([zeros, prof * cos_p, zeros]),
        "velocity": np.column_stack([zeros, omega * prof * sin_p, zeros]),
        "acceleration": np.column_stack([zeros, -(omega**2) * prof * cos_p, zeros]),
    }


def eval_rayleigh_fields(
    mode: dict, coords: np.ndarray, time_s: float, *, upper_layer_mask: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    x_c = coords[:, 0]
    z_c = coords[:, 2]
    k = mode["wavenumber"]
    omega = mode["omega"]
    nu1_sq = mode["nu1_sq"]
    gam1_sq = mode["gam1_sq"]
    nu2 = mode["nu2"]
    gam2 = mode["gam2"]
    a1, a2, b1, b2, a3, b3 = mode["eigenvector"]

    upper = (z_c <= INTERFACE_Z_M) if upper_layer_mask is None else upper_layer_mask
    u_prof = np.empty_like(z_c)
    w_prof = np.empty_like(z_c)

    if np.any(upper):
        zu = z_c[upper]
        c_nu = _c_basis(nu1_sq, zu)
        s_nu = _s_basis(nu1_sq, zu)
        c_gam = _c_basis(gam1_sq, zu)
        s_gam = _s_basis(gam1_sq, zu)
        phi1 = a1 * c_nu / k + a2 * s_nu
        dphi1 = a1 * (nu1_sq / k) * s_nu + a2 * c_nu
        psi1 = b1 * c_gam / k + b2 * s_gam
        dpsi1 = b1 * (gam1_sq / k) * s_gam + b2 * c_gam
        u_prof[upper] = k * phi1 - dpsi1
        w_prof[upper] = dphi1 - k * psi1

    lower = ~upper
    if np.any(lower):
        zl = z_c[lower] - INTERFACE_Z_M
        exp_nu = np.exp(-nu2 * zl)
        exp_gam = np.exp(-gam2 * zl)
        u_prof[lower] = a3 * exp_nu + b3 * (gam2 / k) * exp_gam
        w_prof[lower] = -a3 * (nu2 / k) * exp_nu - b3 * exp_gam

    phase = k * x_c - omega * time_s
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)
    zeros = np.zeros_like(x_c)
    return {
        "displacement": np.column_stack([u_prof * cos_p, zeros, w_prof * sin_p]),
        "velocity": np.column_stack([omega * u_prof * sin_p, zeros, -omega * w_prof * cos_p]),
        "acceleration": np.column_stack(
            [-(omega**2) * u_prof * cos_p, zeros, -(omega**2) * w_prof * sin_p]
        ),
    }


def build_depth_edges(min_decay_rate: float, lz_min_extra: float = 0.0) -> tuple[np.ndarray, int]:
    """8+ uniform cells in [0, 1000] m aligned with interface; stretched below to decay < 1e-9."""
    nz_upper = 8
    upper_edges = np.linspace(0.0, INTERFACE_Z_M, nz_upper + 1)
    # Require exp(-min_decay_rate * (lz - H)) <= 1e-9 => lz - H >= ln(1e9) / min_decay_rate
    depth_below = max(float(np.log(1.0e9) / min_decay_rate), lz_min_extra, 4000.0)
    # Geometric stretching starting at dz0 = 125 m with mild growth ratio ~1.12
    dz0 = INTERFACE_Z_M / nz_upper
    growth = 1.12
    dz_list = []
    accum = 0.0
    while accum < depth_below:
        dz = dz0 * (growth ** len(dz_list))
        dz_list.append(dz)
        accum += dz
    lower_edges = INTERFACE_Z_M + np.cumsum(dz_list)
    return np.concatenate([upper_edges, lower_edges]), nz_upper


def run_single_mode(mode_type: str, frequency_hz: float, solver_bin: Path) -> bool:
    if mode_type == "love":
        mode = solve_love_mode(frequency_hz)
        min_decay = mode["p_val"]

        def eval_fn(coords_pts: np.ndarray, time_s: float, upper=None):
            return eval_love_fields(mode, coords_pts, time_s)
    else:
        mode = solve_rayleigh_mode(frequency_hz)
        min_decay = min(mode["nu2"], mode["gam2"])

        def eval_fn(coords_pts: np.ndarray, time_s: float, upper=None):
            return eval_rayleigh_fields(mode, coords_pts, time_s, upper_layer_mask=upper)

    wavelength_m = mode["wavelength_m"]
    z_edges, nz_upper = build_depth_edges(min_decay)
    lz_m = float(z_edges[-1])
    nx_elements = 10  # >= 8 cells per wavelength
    ny_elements = 2
    x_edges = np.linspace(0.0, wavelength_m, nx_elements + 1)
    y_edges = np.linspace(0.0, 2.0 * (wavelength_m / nx_elements), ny_elements + 1)
    nz_elements = len(z_edges) - 1

    order = 4
    ngll = order + 1
    gll_pts = gll_quadrature_points(order)
    min_dx = (
        min(float(np.min(np.diff(x_edges))), float(np.min(np.diff(z_edges))))
        * 0.5
        * float(np.min(np.diff(gll_pts)))
    )
    # Choose solver_dt strictly dividing one period and satisfying CFL < 0.35
    period_s = 1.0 / frequency_hz
    duration_s = 5.0 * period_s
    max_dt = 0.30 * min_dx / VP_2
    steps_per_period = int(np.ceil(period_s / max_dt))
    # Round up to multiple of 20 for clean 20 samples/period phase tracking
    steps_per_period = int(np.ceil(steps_per_period / 20.0)) * 20
    solver_dt = period_s / steps_per_period
    sample_stride = steps_per_period // 20
    n_intervals = 5 * steps_per_period
    final_step = 1 + n_intervals
    nsteps = final_step + 1

    mesh = create_rectilinear_hex_mesh(x_edges, y_edges, z_edges)
    topo_dict = extract_topology(mesh)
    topology = TopologyData(
        n_vertex=topo_dict["vertex_to_coord"].shape[0],
        n_edge=topo_dict["edge_to_vertex"].shape[0],
        n_surface=topo_dict["surface_to_edge"].shape[0],
        n_cell=topo_dict["cell_to_surface"].shape[0],
        vertex_to_coord=topo_dict["vertex_to_coord"],
        edge_to_vertex=topo_dict["edge_to_vertex"],
        surface_to_edge=topo_dict["surface_to_edge"],
        cell_to_surface=topo_dict["cell_to_surface"],
    )
    coords, jacobian, dxi_dx, geom_mass = compute_gll_geometry(topology, order)

    iz_grid, iy_grid, ix_grid = np.meshgrid(
        np.arange(nz_elements), np.arange(ny_elements), np.arange(nx_elements), indexing="ij"
    )
    cell_ix, cell_iy, cell_iz = ix_grid.ravel(), iy_grid.ravel(), iz_grid.ravel()
    is_upper_cell = cell_iz < nz_upper
    n_cells = len(cell_iz)
    shape = (n_cells, ngll, ngll, ngll)

    rho_arr = np.where(is_upper_cell[:, None, None, None], RHO_1, RHO_2)
    vp_arr = np.where(is_upper_cell[:, None, None, None], VP_1, VP_2)
    vs_arr = np.where(is_upper_cell[:, None, None, None], VS_1, VS_2)
    mu_arr = np.where(is_upper_cell[:, None, None, None], MU_1, MU_2)
    lam_arr = np.where(is_upper_cell[:, None, None, None], LAM_1, LAM_2)
    mass_arr = geom_mass * rho_arr

    gll_i, gll_j, gll_k = np.meshgrid(
        np.arange(ngll), np.arange(ngll), np.arange(ngll), indexing="ij"
    )
    nx_nodes = nx_elements * order
    ny_nodes = ny_elements * order
    nz_nodes = nz_elements * order + 1
    global_ix = (cell_ix[:, None, None, None] * order + gll_i[None, ...]) % nx_nodes
    global_iy = (cell_iy[:, None, None, None] * order + gll_j[None, ...]) % ny_nodes
    global_iz = cell_iz[:, None, None, None] * order + gll_k[None, ...]
    node_ids = ((global_iz * ny_nodes + global_iy) * nx_nodes + global_ix).astype(np.int32)
    n_unique_nodes = nx_nodes * ny_nodes * nz_nodes
    unique_coords = np.empty((n_unique_nodes, 3), dtype=np.float64)
    unique_coords[node_ids.ravel()] = coords.reshape(-1, 3)

    # Assemble nodal mass for initialization discrepancy check.
    nodal_mass = np.zeros(n_unique_nodes, dtype=np.float64)
    np.add.at(nodal_mass, node_ids.ravel(), mass_arr.ravel())

    tmp_parent = PROJECT_ROOT / "tmp"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(
        tempfile.mkdtemp(dir=tmp_parent, prefix=f"layered_{mode_type}_{frequency_hz}_")
    )
    try:
        (work_dir / "partitions").mkdir()
        (work_dir / "output").mkdir()

        # Write partition_0.h5
        with h5py.File(work_dir / "partitions" / "partition_0.h5", "w") as part_file:
            part_file.create_group("partition").create_dataset(
                "local_cell_ids", data=np.arange(n_cells, dtype=np.int64), compression=None
            )
            part_file.create_group("partition/exchange")
            field = part_file.create_group("field/cell")
            field.attrs["n_rank_node"] = n_unique_nodes
            field.create_dataset("mass", data=mass_arr, compression=None)
            field.create_dataset("jacobian", data=jacobian, compression=None)
            field.create_dataset("density", data=np.broadcast_to(rho_arr, shape), compression=None)
            field.create_dataset("vp", data=np.broadcast_to(vp_arr, shape), compression=None)
            field.create_dataset("vs", data=np.broadcast_to(vs_arr, shape), compression=None)
            field.create_dataset("mu", data=np.broadcast_to(mu_arr, shape), compression=None)
            field.create_dataset("lambda", data=np.broadcast_to(lam_arr, shape), compression=None)
            field.create_dataset("damping", data=np.zeros(shape), compression=None)
            field.create_dataset("dxi_dx", data=dxi_dx, compression=None)
            field.create_dataset("coords", data=coords, compression=None)
            field.create_dataset("local_cell2global_node", data=node_ids, compression=None)
            field.create_dataset("local_cell2rank_node", data=node_ids, compression=None)

        initial = eval_fn(unique_coords, 0.0)
        # First measure discrete initial acceleration -M^-1 K u(0) separately via 1 zero-dt run.
        init_cfg = work_dir / "config_init.h5"
        with h5py.File(init_cfg, "w") as cf:
            sim = cf.create_group("simulation")
            sim.attrs.update(
                title="init_accel_probe",
                polynomial_order=order,
                solver_dt=solver_dt,
                output_dt_s=solver_dt * 2,
                snapshot_stride=2,
                nsteps=3,
                cfl_safety=0.5,
                snapshot_precision="float64",
                restart_dt_s=0.0,
                log_stride=10,
                nx_elements=nx_elements,
                ny_elements=ny_elements,
                nz_elements=nz_elements,
            )
            cf.create_group("output/wavefield").attrs.update(
                enabled=1,
                dt_s=solver_dt * 2,
                stride=2,
                precision="float64",
                include_pml=1,
                fields="acceleration",
            )
            cf.create_group("domain").attrs.update(
                xmin=0.0, xmax=wavelength_m, ymin=0.0, ymax=float(y_edges[-1]), zmin=0.0, zmax=lz_m
            )
            src = cf.create_group("source")
            src.attrs.update(x=0.0, y=0.0, z=0.0)
            src.create_dataset("stf_t", data=np.array([0.0]), compression=None)
            src.create_dataset("stf_values", data=np.array([0.0]), compression=None)
            sg = src.create_group("cells")
            sg.create_dataset("cell_ids", data=np.array([0], dtype=np.int64), compression=None)
            sg.create_dataset("weights", data=np.zeros((1, ngll**3)), compression=None)
        with h5py.File(work_dir / "output" / "restart_0.h5", "w") as rf:
            rf.attrs.update(
                rank=0, ngll=ngll, use_global_dof=1, n_rank_node=n_unique_nodes, step=1, time_s=0.0
            )
            rf.create_dataset(
                "displacement", data=initial["displacement"].ravel(), compression=None
            )
            rf.create_dataset("velocity", data=np.zeros(n_unique_nodes * 3), compression=None)
            rf.create_dataset("acceleration", data=np.zeros(n_unique_nodes * 3), compression=None)
            rf.create_dataset("pml_damping", data=np.zeros(n_unique_nodes), compression=None)
        subprocess.run(
            [str(solver_bin), "--config", str(init_cfg), "--output-dir", "output", "--resume"],
            cwd=work_dir,
            check=True,
            capture_output=True,
            text=True,
        )
        with h5py.File(work_dir / "output" / "record_0_2.h5", "r") as rec:
            accel_disc = np.asarray(rec["acceleration"][0], dtype=np.float64)
        diff_a0 = accel_disc - initial["acceleration"]
        init_accel_err = float(
            np.sqrt(
                np.sum(nodal_mass[:, None] * diff_a0**2)
                / np.sum(nodal_mass[:, None] * initial["acceleration"] ** 2)
            )
        )
        max_a0_node = int(np.argmax(np.linalg.norm(diff_a0, axis=1)))
        max_a0_z = float(unique_coords[max_a0_node, 2])

        # Clean output dir and run the actual 5-period free evolution from theoretical (u, v, -w^2 u).
        shutil.rmtree(work_dir / "output")
        (work_dir / "output").mkdir()
        # Surface line stations along z = 0, y = 0 for spatial Fourier phase tracking
        x_sta = np.linspace(0.0, wavelength_m, 16, endpoint=False)
        sta_coords = np.column_stack([x_sta, np.zeros_like(x_sta), np.zeros_like(x_sta)])
        sta_cell_ids = []
        sta_weights = []
        for pt in sta_coords:
            ix = int(
                np.clip(np.searchsorted(x_edges, pt[0], side="right") - 1, 0, nx_elements - 1)
            )
            cell_id = ix  # iy=0, iz=0
            xi = 2.0 * (pt[0] - x_edges[ix]) / (x_edges[ix + 1] - x_edges[ix]) - 1.0
            eta = -1.0
            zeta = -1.0
            w1d = []
            for coord in (xi, eta, zeta):
                basis = np.ones(ngll, dtype=np.float64)
                for m in range(ngll):
                    for n in range(ngll):
                        if m != n:
                            basis[m] *= (coord - gll_pts[n]) / (gll_pts[m] - gll_pts[n])
                w1d.append(basis)
            sta_cell_ids.append(cell_id)
            sta_weights.append(np.einsum("i,j,k->ijk", w1d[0], w1d[1], w1d[2]).ravel())

        with h5py.File(work_dir / "config.h5", "w") as cf:
            sim = cf.create_group("simulation")
            sim.attrs.update(
                title=f"layered_{mode_type}_{frequency_hz}",
                polynomial_order=order,
                solver_dt=solver_dt,
                output_dt_s=solver_dt * final_step,
                snapshot_stride=final_step,
                nsteps=nsteps,
                cfl_safety=0.5,
                snapshot_precision="float64",
                restart_dt_s=0.0,
                log_stride=final_step,
                nx_elements=nx_elements,
                ny_elements=ny_elements,
                nz_elements=nz_elements,
            )
            cf.create_group("output/wavefield").attrs.update(
                enabled=1,
                dt_s=solver_dt * final_step,
                stride=final_step,
                precision="float64",
                include_pml=1,
                fields="displacement,stress",
            )
            st_grp = cf.create_group("output/stations")
            st_grp.attrs.update(
                enabled=1,
                dt_s=solver_dt * sample_stride,
                stride=sample_stride,
                precision="float64",
                fields="displacement",
                n_stations=len(x_sta),
                n_strain_entries=0,
            )
            st_grp.create_dataset(
                "names",
                data=np.asarray(
                    [f"S{idx:02d}".encode("ascii") for idx in range(len(x_sta))], dtype="S4"
                ),
                compression=None,
            )
            st_grp.create_dataset("coords", data=sta_coords, compression=None)
            st_grp.create_dataset(
                "canonical_cell_ids",
                data=np.asarray(sta_cell_ids, dtype=np.int64),
                compression=None,
            )
            st_grp.create_dataset(
                "canonical_weights",
                data=np.asarray(sta_weights, dtype=np.float64),
                compression=None,
            )
            cf.create_group("domain").attrs.update(
                xmin=0.0, xmax=wavelength_m, ymin=0.0, ymax=float(y_edges[-1]), zmin=0.0, zmax=lz_m
            )
            src = cf.create_group("source")
            src.attrs.update(x=0.0, y=0.0, z=0.0)
            src.create_dataset("stf_t", data=np.array([0.0]), compression=None)
            src.create_dataset("stf_values", data=np.array([0.0]), compression=None)
            sg = src.create_group("cells")
            sg.create_dataset("cell_ids", data=np.array([0], dtype=np.int64), compression=None)
            sg.create_dataset("weights", data=np.zeros((1, ngll**3)), compression=None)

        with h5py.File(work_dir / "output" / "restart_0.h5", "w") as rf:
            rf.attrs.update(
                rank=0, ngll=ngll, use_global_dof=1, n_rank_node=n_unique_nodes, step=1, time_s=0.0
            )
            rf.create_dataset(
                "displacement", data=initial["displacement"].ravel(), compression=None
            )
            rf.create_dataset("velocity", data=initial["velocity"].ravel(), compression=None)
            rf.create_dataset(
                "acceleration", data=initial["acceleration"].ravel(), compression=None
            )
            rf.create_dataset("pml_damping", data=np.zeros(n_unique_nodes), compression=None)

        subprocess.run(
            [str(solver_bin), "--output-dir", "output", "--resume"],
            cwd=work_dir,
            check=True,
            capture_output=True,
            text=True,
        )

        # Measure phase speed from spatial Fourier phase slope vs time (independent of input f!)
        with h5py.File(work_dir / "output" / "stations.h5", "r") as sf:
            sta_disp = np.asarray(sf["displacement"], dtype=np.float64)  # [nt, n_sta, 3]
            sta_steps = np.asarray(sf["steps"], dtype=np.int64)
        t_samples = (sta_steps - 1) * solver_dt
        main_comp = 1 if mode_type == "love" else 0
        # u(x, 0, t) = A cos(k x - omega t) => C_1(t) = (2/N) sum u exp(-i k x) = A exp(-i omega t)
        exp_factor = np.exp(-1j * mode["wavenumber"] * x_sta)
        fourier_c1 = np.mean(sta_disp[:, :, main_comp] * exp_factor[None, :], axis=1)
        phases = np.unwrap(-np.angle(fourier_c1))
        slope, _ = np.polyfit(t_samples, phases, 1)
        c_meas = float(slope / mode["wavenumber"])
        speed_err = abs(c_meas - mode["phase_speed"]) / mode["phase_speed"]

        # Read final snapshot at step = final_step (t = 5 * T)
        with h5py.File(work_dir / "output" / f"record_0_{final_step}.h5", "r") as rec:
            disp_final = np.asarray(rec["displacement"][0], dtype=np.float64)
            stress_final = np.asarray(rec["stress"][0], dtype=np.float64)  # [n_cell, n_node, 6]
        exact_final = eval_fn(unique_coords, duration_s)["displacement"]

        if mode_type == "love":
            main_err = float(
                np.linalg.norm(disp_final[:, 1] - exact_final[:, 1])
                / np.linalg.norm(exact_final[:, 1])
            )
            leak_ratio = float(
                np.linalg.norm(disp_final[:, [0, 2]]) / np.linalg.norm(exact_final[:, 1])
            )
        else:
            main_err = float(
                np.linalg.norm(disp_final[:, [0, 2]] - exact_final[:, [0, 2]])
                / np.linalg.norm(exact_final[:, [0, 2]])
            )
            leak_ratio = float(
                np.linalg.norm(disp_final[:, 1]) / np.linalg.norm(exact_final[:, [0, 2]])
            )

        # Free-surface traction (z = 0, iz = 0, k = 0) and interface jump (z = 1000^- vs 1000^+)
        stress_5d = stress_final.reshape(n_cells, ngll, ngll, ngll, 6)
        surf_mask = cell_iz == 0
        surf_trac = stress_5d[surf_mask, :, :, 0, :][:, :, :, [4, 5, 2]]  # xz, yz, zz
        peak_stress = float(np.max(np.abs(stress_final)))
        surf_trac_ratio = float(np.max(np.abs(surf_trac)) / peak_stress)

        # Interface cells: iz == nz_upper - 1 (k = ngll-1 -> z=1000^-) vs iz == nz_upper (k = 0 -> z=1000^+)
        upper_iface_mask = cell_iz == (nz_upper - 1)
        lower_iface_mask = cell_iz == nz_upper
        upper_trac = stress_5d[upper_iface_mask, :, :, ngll - 1, :][:, :, :, [4, 5, 2]]
        lower_trac = stress_5d[lower_iface_mask, :, :, 0, :][:, :, :, [4, 5, 2]]
        iface_trac_jump = float(np.max(np.abs(upper_trac - lower_trac)) / peak_stress)
        bottom_decay = float(np.exp(-min_decay * (lz_m - INTERFACE_Z_M)))

        if not (
            np.isfinite(speed_err)
            and np.isfinite(main_err)
            and np.isfinite(leak_ratio)
            and np.isfinite(init_accel_err)
            and np.isfinite(surf_trac_ratio)
            and np.isfinite(iface_trac_jump)
            and np.isfinite(mode["bc_residual"])
            and np.isfinite(bottom_decay)
        ):
            raise RuntimeError(f"Non-finite metric detected for {mode_type} f={frequency_hz} Hz")
        ref_prereq_ok = mode["bc_residual"] < 1.0e-8 and bottom_decay <= 1.0e-8
        sem_acc_ok = speed_err <= 5.0e-3 and main_err <= 2.0e-2 and leak_ratio <= 1.0e-3
        weak_form_ok = (
            init_accel_err <= 5.0e-3 and surf_trac_ratio <= 1.0e-3 and iface_trac_jump <= 1.0e-3
        )
        ok = ref_prereq_ok and sem_acc_ok and weak_form_ok
        print(
            f"  {'PASS' if ok else 'FAIL'} {mode_type.upper():8s} f={frequency_hz:.1f} Hz | "
            f"c_ref={mode['phase_speed']:.4f} c_meas={c_meas:.4f} speed_err={speed_err:.4e} "
            f"mode_err={main_err:.4e} leak={leak_ratio:.4e} bc_res={mode['bc_residual']:.3e} | "
            f"lz={lz_m:.0f}m (nz={nz_elements}, decay={bottom_decay:.2e}) "
            f"dt={solver_dt:.6f}s nsteps={n_intervals} | "
            f"[Weak-Form Sanity] init_a0_err={init_accel_err:.3e} (z={max_a0_z:.1f}m) "
            f"surf_trac={surf_trac_ratio:.3e} iface_trac_jump={iface_trac_jump:.3e}"
        )
        return ok
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    args = parser.parse_args()
    if args.backend not in ("cpu", "auto"):
        raise ValueError("Group 7 runs on FP64 CPU MPI")
    bin_dir = Path(os.environ.get("SEM_BIN_DIR", PROJECT_ROOT / "bin-fp64"))
    solver_bin = bin_dir / "sem_solver_elastic_mpi"
    if not solver_bin.is_file():
        raise FileNotFoundError(f"Solver binary not found: {solver_bin}")

    print("=== Group 7 Two-Layer Love & Rayleigh Fundamental Modes (5 periods, FP64 CPU) ===")
    all_ok = True
    for mode_type in ("love", "rayleigh"):
        for freq_hz in (0.5, 1.0):
            all_ok = run_single_mode(mode_type, freq_hz, solver_bin) and all_ok
    print(f"  verdict={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
