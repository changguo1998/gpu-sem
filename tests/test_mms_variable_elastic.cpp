// tests/test_mms_variable_elastic.cpp — Group 6: Continuous variable-coefficient elastic MMS.
//
// Domain: [0, 1000]^3 m, 4^3 regular cells, polynomial order 5 (NGLL=6).
// Variable coefficients:
//   rho(X)    = rho0 * (1 + 0.1 * X)
//   lambda(Y) = lambda0 * (1 + 0.2 * Y)
//   mu(Z)     = mu0 * (1 + 0.15 * Z)
// Manufactured displacement:
//   b(s) = s^2 * (1 - s)^2, u(x,y,z,t) = 1e-3 * (1, -2, 3) * b(X)b(Y)b(Z) * cos(2*pi*t)
//   (Exact zero displacement, zero strain, and zero traction on all six faces.)
//
// Directly calls production gather_from_rank, sem_elastic::compute_element_residual,
// scatter_to_rank, and GLL helpers.
//
// CLI mode:
//   test_mms_variable_elastic --verify-mms [--cross-check-dir <dir>]

#define CATCH_CONFIG_RUNNER
#include <hdf5.h>

#include <algorithm>
#include <array>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sem/assembly.hpp"
#include "sem/element.hpp"
#include "sem/gll.hpp"
#include "sem/io.hpp"
#include "sem/kernel_helpers.hpp"
#include "sem/restart.hpp"
#include "sem/types.hpp"

namespace {

constexpr double kDomainLength = 1000.0;
constexpr int kElementsPerAxis = 4;
constexpr int kPolyOrder = 5;
constexpr int kNgll = kPolyOrder + 1;
constexpr int kNodePerCell = kNgll * kNgll * kNgll;
constexpr double kDensityBase = 2500.0;
constexpr double kVpBase = 4000.0;
constexpr double kVsBase = 2300.0;
constexpr double kMuBase = kDensityBase * kVsBase * kVsBase;
constexpr double kLambdaBase = kDensityBase * (kVpBase * kVpBase - 2.0 * kVsBase * kVsBase);
constexpr double kOmega = 2.0 * M_PI;
constexpr double kAmp[3] = {1.0e-3, -2.0e-3, 3.0e-3};
constexpr double kSolverDt = 0.00025;  // 0.25 ms <= 0.5 ms, exact divisor of 0.125 and 0.5 s
constexpr double kInitAccelTol = 1.0e-8;
constexpr double kDynamicTol = 1.0e-4;
constexpr double kCrossCheckTol = 1.0e-13;

double bump_val(double s) {
    const double one_m = 1.0 - s;
    return s * s * one_m * one_m;
}

double bump_d1(double s) {
    return 2.0 * s * (1.0 - s) * (1.0 - 2.0 * s);
}

double bump_d2(double s) {
    return 2.0 - 12.0 * s + 12.0 * s * s;
}

double rho_at(double x) {
    return kDensityBase * (1.0 + 0.1 * (x / kDomainLength));
}

double lambda_at(double y) {
    return kLambdaBase * (1.0 + 0.2 * (y / kDomainLength));
}

double mu_at(double z) {
    return kMuBase * (1.0 + 0.15 * (z / kDomainLength));
}

// Evaluate spatial factor phi(x,y,z), first and second derivatives, and analytical body force
// density f^(0)(x,y,z) such that f(x,y,z,t) = f^(0)(x,y,z) * cos(omega * t).
std::array<double, 3> analytical_body_force_amp(double x, double y, double z) {
    const double X = x / kDomainLength;
    const double Y = y / kDomainLength;
    const double Z = z / kDomainLength;
    const double inv_L = 1.0 / kDomainLength;
    const double inv_L2 = inv_L * inv_L;

    const double bx = bump_val(X), dx = bump_d1(X), dxx = bump_d2(X);
    const double by = bump_val(Y), dy = bump_d1(Y), dyy = bump_d2(Y);
    const double bz = bump_val(Z), dz = bump_d1(Z), dzz = bump_d2(Z);

    const double phi = bx * by * bz;
    const double dphi[3] = {dx * by * bz * inv_L, bx * dy * bz * inv_L, bx * by * dz * inv_L};
    const double d2phi[3][3] = {
        {dxx * by * bz * inv_L2, dx * dy * bz * inv_L2, dx * by * dz * inv_L2},
        {dx * dy * bz * inv_L2, bx * dyy * bz * inv_L2, bx * dy * dz * inv_L2},
        {dx * by * dz * inv_L2, bx * dy * dz * inv_L2, bx * by * dzz * inv_L2},
    };

    const double rho_val = rho_at(x);
    const double lam_val = lambda_at(y);
    const double mu_val = mu_at(z);
    const double dlam_dy = 0.2 * kLambdaBase * inv_L;
    const double dmu_dz = 0.15 * kMuBase * inv_L;

    double strain[3][3];
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            strain[row][col] = 0.5 * (kAmp[row] * dphi[col] + kAmp[col] * dphi[row]);
        }
    }
    const double theta = kAmp[0] * dphi[0] + kAmp[1] * dphi[1] + kAmp[2] * dphi[2];
    const double dtheta[3] = {
        kAmp[0] * d2phi[0][0] + kAmp[1] * d2phi[1][0] + kAmp[2] * d2phi[2][0],
        kAmp[0] * d2phi[0][1] + kAmp[1] * d2phi[1][1] + kAmp[2] * d2phi[2][1],
        kAmp[0] * d2phi[0][2] + kAmp[1] * d2phi[1][2] + kAmp[2] * d2phi[2][2],
    };
    const double lap_phi = d2phi[0][0] + d2phi[1][1] + d2phi[2][2];

    const double dlam[3] = {0.0, dlam_dy, 0.0};
    std::array<double, 3> force{};
    for (int comp = 0; comp < 3; ++comp) {
        const double div_sigma = dlam[comp] * theta + lam_val * dtheta[comp] +
                                 2.0 * dmu_dz * strain[comp][2] +
                                 mu_val * (kAmp[comp] * lap_phi + dtheta[comp]);
        force[comp] = -kOmega * kOmega * rho_val * kAmp[comp] * phi - div_sigma;
    }
    return force;
}

std::array<double, 6> analytical_stress_voigt(double x, double y, double z, double time_s) {
    const double cos_t = std::cos(kOmega * time_s);
    const double X = x / kDomainLength;
    const double Y = y / kDomainLength;
    const double Z = z / kDomainLength;
    const double inv_L = 1.0 / kDomainLength;
    const double bx = bump_val(X), dx = bump_d1(X);
    const double by = bump_val(Y), dy = bump_d1(Y);
    const double bz = bump_val(Z), dz = bump_d1(Z);
    const double dphi[3] = {dx * by * bz * inv_L, bx * dy * bz * inv_L, bx * by * dz * inv_L};
    const double lam_val = lambda_at(y);
    const double mu_val = mu_at(z);
    const double eps_xx = kAmp[0] * dphi[0] * cos_t;
    const double eps_yy = kAmp[1] * dphi[1] * cos_t;
    const double eps_zz = kAmp[2] * dphi[2] * cos_t;
    const double eps_xy = 0.5 * (kAmp[0] * dphi[1] + kAmp[1] * dphi[0]) * cos_t;
    const double eps_xz = 0.5 * (kAmp[0] * dphi[2] + kAmp[2] * dphi[0]) * cos_t;
    const double eps_yz = 0.5 * (kAmp[1] * dphi[2] + kAmp[2] * dphi[1]) * cos_t;
    const double theta = eps_xx + eps_yy + eps_zz;
    return {
        lam_val * theta + 2.0 * mu_val * eps_xx,
        lam_val * theta + 2.0 * mu_val * eps_yy,
        lam_val * theta + 2.0 * mu_val * eps_zz,
        2.0 * mu_val * eps_xy,
        2.0 * mu_val * eps_xz,
        2.0 * mu_val * eps_yz,
    };
}

sem::RankData build_mms_mesh(std::vector<double>& global_coords_out,
                             std::vector<double>& rank_node_mass_out,
                             std::vector<sem::Real>& gll_nodes_out,
                             std::vector<sem::Real>& gll_weights_out,
                             std::vector<sem::Real>& deriv_out) {
    gll_nodes_out = sem::gll_nodes(kPolyOrder);
    gll_weights_out = sem::gll_weights(kPolyOrder, gll_nodes_out);
    deriv_out = sem::gll_derivative_matrix(kPolyOrder, gll_nodes_out);

    const int n_cell = kElementsPerAxis * kElementsPerAxis * kElementsPerAxis;
    const int n_axis_nodes = kElementsPerAxis * kPolyOrder + 1;
    const int n_global_node = n_axis_nodes * n_axis_nodes * n_axis_nodes;
    const double cell_size = kDomainLength / kElementsPerAxis;
    const double half_size = 0.5 * cell_size;

    sem::RankData part;
    part.ngll = kNgll;
    part.n_local_cell = n_cell;
    part.n_total_cell = n_cell;
    part.n_rank_node = n_global_node;
    part.has_cpml = false;
    part.has_attenuation = false;

    const size_t total_local = static_cast<size_t>(n_cell) * kNodePerCell;
    part.coords.resize(total_local * 3);
    part.jacobian.resize(total_local);
    part.dxi_dx.assign(total_local * 9, 0.0);
    part.mass.resize(total_local);
    part.density.resize(total_local);
    part.lambda_.resize(total_local);
    part.mu_.resize(total_local);
    part.vp.resize(total_local);
    part.vs.resize(total_local);
    part.pml_damping.assign(total_local, 0.0);
    part.is_pml.assign(n_cell, 0);
    part.local_cell2rank_node.resize(total_local);
    part.local_cell2global_node.resize(total_local);
    global_coords_out.assign(static_cast<size_t>(n_global_node) * 3, 0.0);
    rank_node_mass_out.assign(n_global_node, 0.0);

    for (int cell_z = 0; cell_z < kElementsPerAxis; ++cell_z) {
        for (int cell_y = 0; cell_y < kElementsPerAxis; ++cell_y) {
            for (int cell_x = 0; cell_x < kElementsPerAxis; ++cell_x) {
                const int cell = (cell_z * kElementsPerAxis + cell_y) * kElementsPerAxis + cell_x;
                part.local_cell_ids.push_back(cell);
                for (int i = 0; i < kNgll; ++i) {
                    for (int j = 0; j < kNgll; ++j) {
                        for (int k = 0; k < kNgll; ++k) {
                            const size_t flat_idx =
                                static_cast<size_t>(cell) * kNodePerCell +
                                static_cast<size_t>((i * kNgll + j) * kNgll + k);
                            const double coord_x =
                                (cell_x + 0.5 * (gll_nodes_out[i] + 1.0)) * cell_size;
                            const double coord_y =
                                (cell_y + 0.5 * (gll_nodes_out[j] + 1.0)) * cell_size;
                            const double coord_z =
                                (cell_z + 0.5 * (gll_nodes_out[k] + 1.0)) * cell_size;
                            const double rho_val = rho_at(coord_x);
                            const double lam_val = lambda_at(coord_y);
                            const double mu_val = mu_at(coord_z);
                            const double jac = half_size * half_size * half_size;
                            const double mass_val = rho_val * jac * gll_weights_out[i] *
                                                    gll_weights_out[j] * gll_weights_out[k];

                            part.coords[flat_idx * 3 + 0] = coord_x;
                            part.coords[flat_idx * 3 + 1] = coord_y;
                            part.coords[flat_idx * 3 + 2] = coord_z;
                            part.jacobian[flat_idx] = jac;
                            part.dxi_dx[flat_idx * 9 + 0] = 1.0 / half_size;
                            part.dxi_dx[flat_idx * 9 + 4] = 1.0 / half_size;
                            part.dxi_dx[flat_idx * 9 + 8] = 1.0 / half_size;
                            part.density[flat_idx] = rho_val;
                            part.lambda_[flat_idx] = lam_val;
                            part.mu_[flat_idx] = mu_val;
                            part.vp[flat_idx] = std::sqrt((lam_val + 2.0 * mu_val) / rho_val);
                            part.vs[flat_idx] = std::sqrt(mu_val / rho_val);
                            part.mass[flat_idx] = mass_val;

                            const int gx = cell_x * kPolyOrder + i;
                            const int gy = cell_y * kPolyOrder + j;
                            const int gz = cell_z * kPolyOrder + k;
                            const int32_t gid = (gz * n_axis_nodes + gy) * n_axis_nodes + gx;
                            part.local_cell2rank_node[flat_idx] = gid;
                            part.local_cell2global_node[flat_idx] = gid;
                            global_coords_out[gid * 3 + 0] = coord_x;
                            global_coords_out[gid * 3 + 1] = coord_y;
                            global_coords_out[gid * 3 + 2] = coord_z;
                            rank_node_mass_out[gid] += mass_val;
                        }
                    }
                }
            }
        }
    }
    return part;
}

std::vector<double> compute_element_stress_voigt(const sem::RankData& part,
                                                 const std::vector<sem::Real>& disp_rank,
                                                 const std::vector<sem::Real>& deriv) {
    const size_t total_local = static_cast<size_t>(part.n_local_cell) * kNodePerCell;
    std::vector<sem::Real> disp_local(total_local * 3, 0.0);
    sem::gather_from_rank(disp_rank, part.local_cell2rank_node, part.n_local_cell, kNodePerCell,
                          disp_local);
    std::vector<double> stress_voigt(total_local * 6, 0.0);
    for (int cell = 0; cell < part.n_local_cell; ++cell) {
        const size_t cell_base = static_cast<size_t>(cell) * kNodePerCell;
        const sem::Real* cell_disp = disp_local.data() + cell_base * 3;
        for (int i = 0; i < kNgll; ++i) {
            for (int j = 0; j < kNgll; ++j) {
                for (int k = 0; k < kNgll; ++k) {
                    const int node_idx = (i * kNgll + j) * kNgll + k;
                    const size_t flat_idx = cell_base + node_idx;
                    sem::Real dudxi[3], dudeta[3], dudzeta[3];
                    sem::compute_reference_gradient(i, j, k, kNgll, deriv.data(), cell_disp, dudxi,
                                                    dudeta, dudzeta);
                    sem::Real disp_grad[3][3];
                    sem::transform_to_physical(dudxi, dudeta, dudzeta, &part.dxi_dx[flat_idx * 9],
                                               disp_grad);
                    sem::Real strain[3][3];
                    sem::compute_strain_tensor(disp_grad, strain);
                    const double theta = strain[0][0] + strain[1][1] + strain[2][2];
                    const double lam = part.lambda_[flat_idx];
                    const double mu = part.mu_[flat_idx];
                    stress_voigt[flat_idx * 6 + 0] = lam * theta + 2.0 * mu * strain[0][0];
                    stress_voigt[flat_idx * 6 + 1] = lam * theta + 2.0 * mu * strain[1][1];
                    stress_voigt[flat_idx * 6 + 2] = lam * theta + 2.0 * mu * strain[2][2];
                    stress_voigt[flat_idx * 6 + 3] = 2.0 * mu * strain[0][1];
                    stress_voigt[flat_idx * 6 + 4] = 2.0 * mu * strain[0][2];
                    stress_voigt[flat_idx * 6 + 5] = 2.0 * mu * strain[1][2];
                }
            }
        }
    }
    return stress_voigt;
}

template <typename CandT, typename RefT>
double relative_l2_with_loc(const std::vector<CandT>& candidate,
                            const std::vector<RefT>& reference, double norm_denom,
                            size_t& max_idx_out, double& max_abs_out) {
    double diff_sq = 0.0;
    max_abs_out = 0.0;
    max_idx_out = 0;
    for (size_t idx = 0; idx < candidate.size(); ++idx) {
        const double abs_diff =
            std::abs(static_cast<double>(candidate[idx]) - static_cast<double>(reference[idx]));
        if (abs_diff > max_abs_out) {
            max_abs_out = abs_diff;
            max_idx_out = idx;
        }
        diff_sq += abs_diff * abs_diff;
    }
    return std::sqrt(diff_sq) / std::max(norm_denom, 1.0e-300);
}

double vec_norm(const std::vector<double>& vec) {
    double sum_sq = 0.0;
    for (double val : vec)
        sum_sq += val * val;
    return std::sqrt(sum_sq);
}

std::vector<double> read_h5_double(const std::string& path, const char* dataset_name) {
    hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0)
        throw std::runtime_error("Cannot open: " + path);
    auto out = sem::read_dataset_double(file_id, dataset_name);
    H5Fclose(file_id);
    return std::vector<double>(out.begin(), out.end());
}

int run_mms_verification(const std::string& cross_check_dir, const std::string& write_init_dir,
                         bool verbose) {
    std::vector<double> global_coords;
    std::vector<double> rank_node_mass;
    std::vector<sem::Real> gll_nodes_1d;
    std::vector<sem::Real> gll_weights_1d;
    std::vector<sem::Real> deriv;
    const sem::RankData part =
        build_mms_mesh(global_coords, rank_node_mass, gll_nodes_1d, gll_weights_1d, deriv);

    const int n_rank_node = part.n_rank_node;
    const int n_rank_dof = n_rank_node * 3;
    const size_t total_local = static_cast<size_t>(part.n_local_cell) * kNodePerCell;

    // Pre-assemble spatial body-force amplitude F_node^(0) using exact GLL quadrature weights.
    std::vector<sem::Real> local_force_amp(total_local * 3, 0.0);
    for (int cell = 0; cell < part.n_local_cell; ++cell) {
        for (int i = 0; i < kNgll; ++i) {
            for (int j = 0; j < kNgll; ++j) {
                for (int k = 0; k < kNgll; ++k) {
                    const size_t flat_idx = static_cast<size_t>(cell) * kNodePerCell +
                                            static_cast<size_t>((i * kNgll + j) * kNgll + k);
                    const double coord_x = part.coords[flat_idx * 3 + 0];
                    const double coord_y = part.coords[flat_idx * 3 + 1];
                    const double coord_z = part.coords[flat_idx * 3 + 2];
                    const auto f_amp = analytical_body_force_amp(coord_x, coord_y, coord_z);
                    const double quad_w = static_cast<double>(gll_weights_1d[i]) *
                                          static_cast<double>(gll_weights_1d[j]) *
                                          static_cast<double>(gll_weights_1d[k]) *
                                          static_cast<double>(part.jacobian[flat_idx]);
                    local_force_amp[flat_idx * 3 + 0] = f_amp[0] * quad_w;
                    local_force_amp[flat_idx * 3 + 1] = f_amp[1] * quad_w;
                    local_force_amp[flat_idx * 3 + 2] = f_amp[2] * quad_w;
                }
            }
        }
    }
    std::vector<sem::Real> global_force_amp(n_rank_dof, 0.0);
    sem::scatter_to_rank(local_force_amp, part.local_cell2rank_node, part.n_local_cell,
                         kNodePerCell, global_force_amp);

    std::vector<sem::Real> disp_exact_0(n_rank_dof, 0.0);
    std::vector<sem::Real> accel_exact_0(n_rank_dof, 0.0);
    for (int node_id = 0; node_id < n_rank_node; ++node_id) {
        const double X = global_coords[node_id * 3 + 0] / kDomainLength;
        const double Y = global_coords[node_id * 3 + 1] / kDomainLength;
        const double Z = global_coords[node_id * 3 + 2] / kDomainLength;
        const double phi = bump_val(X) * bump_val(Y) * bump_val(Z);
        for (int comp = 0; comp < 3; ++comp) {
            disp_exact_0[node_id * 3 + comp] = kAmp[comp] * phi;
            accel_exact_0[node_id * 3 + comp] = -kOmega * kOmega * kAmp[comp] * phi;
        }
    }

    // Compute analytical full-period peaks (used for zero-crossing velocity at t=0.5 s).
    std::vector<double> disp_peak_vec(n_rank_dof, 0.0);
    std::vector<double> vel_peak_vec(n_rank_dof, 0.0);
    for (int dof = 0; dof < n_rank_dof; ++dof) {
        disp_peak_vec[dof] = std::abs(disp_exact_0[dof]);
        vel_peak_vec[dof] = kOmega * std::abs(disp_exact_0[dof]);
    }
    const double disp_peak_norm = vec_norm(disp_peak_vec);
    const double vel_peak_norm = vec_norm(vel_peak_vec);
    std::vector<double> stress_peak_vec(total_local * 6, 0.0);
    for (size_t idx = 0; idx < total_local; ++idx) {
        const auto s0 = analytical_stress_voigt(part.coords[idx * 3 + 0], part.coords[idx * 3 + 1],
                                                part.coords[idx * 3 + 2], 0.0);
        for (int comp = 0; comp < 6; ++comp) {
            stress_peak_vec[idx * 6 + comp] = s0[comp];
        }
    }
    const double stress_peak_norm = vec_norm(stress_peak_vec);

    // Reusable work buffers.
    std::vector<sem::Real> local_cell_disp(total_local * 3, 0.0);
    std::vector<sem::Real> local_cell_res(total_local * 3, 0.0);
    std::vector<sem::Real> rank_res(n_rank_dof, 0.0);

    auto eval_accel = [&](const std::vector<sem::Real>& disp_vec, double time_s,
                          bool include_body_force, std::vector<sem::Real>& accel_out) {
        sem::gather_from_rank(disp_vec, part.local_cell2rank_node, part.n_local_cell, kNodePerCell,
                              local_cell_disp);
        std::fill(local_cell_res.begin(), local_cell_res.end(), 0.0);
        sem::compute_element_residual(part.n_local_cell, part.dxi_dx.data(), part.jacobian.data(),
                                      part.lambda_.data(), part.mu_.data(), deriv.data(),
                                      gll_weights_1d.data(), kNgll, local_cell_disp.data(),
                                      local_cell_res.data());
        std::fill(rank_res.begin(), rank_res.end(), 0.0);
        sem::scatter_to_rank(local_cell_res, part.local_cell2rank_node, part.n_local_cell,
                             kNodePerCell, rank_res);
        const double cos_t = include_body_force ? std::cos(kOmega * time_s) : 0.0;
        accel_out.resize(n_rank_dof);
        for (int dof = 0; dof < n_rank_dof; ++dof) {
            accel_out[dof] =
                (rank_res[dof] + cos_t * global_force_amp[dof]) / rank_node_mass[dof / 3];
        }
    };

    // 1. Check t = 0 assembled acceleration vs analytical acceleration.
    std::vector<sem::Real> accel_h0;
    eval_accel(disp_exact_0, 0.0, true, accel_h0);
    double num_m = 0.0;
    double den_m = 0.0;
    int max_a0_node = 0;
    double max_a0_abs = 0.0;
    for (int node_id = 0; node_id < n_rank_node; ++node_id) {
        const double mass_val = rank_node_mass[node_id];
        for (int comp = 0; comp < 3; ++comp) {
            const int dof = node_id * 3 + comp;
            const double diff = accel_h0[dof] - accel_exact_0[dof];
            num_m += mass_val * diff * diff;
            den_m += mass_val * accel_exact_0[dof] * accel_exact_0[dof];
            if (std::abs(diff) > max_a0_abs) {
                max_a0_abs = std::abs(diff);
                max_a0_node = node_id;
            }
        }
    }
    const double init_accel_mass_err = std::sqrt(num_m / den_m);

    // 2. Advance MMS with Newmark initialized with a_h(0) (2000 steps to t=0.5 s).
    std::vector<sem::Real> disp = disp_exact_0;
    std::vector<sem::Real> vel(n_rank_dof, 0.0);
    std::vector<sem::Real> accel = accel_h0;
    std::vector<sem::Real> disp_tilde(n_rank_dof, 0.0);
    std::vector<sem::Real> accel_new(n_rank_dof, 0.0);

    bool all_ok = init_accel_mass_err <= kInitAccelTol;
    if (verbose) {
        std::cout << std::setprecision(12)
                  << "=== Group 6 Continuous Variable-Coefficient Elastic MMS ===\n"
                  << "  mesh=4x4x4 order=5 (NGLL=6) n_nodes=" << n_rank_node
                  << " solver_dt=" << kSolverDt << "\n"
                  << "  t=0 mass_weighted_accel_err=" << init_accel_mass_err << " (limit "
                  << kInitAccelTol << ") max_abs=" << max_a0_abs << " at node=" << max_a0_node
                  << " xyz=(" << global_coords[max_a0_node * 3 + 0] << ","
                  << global_coords[max_a0_node * 3 + 1] << ","
                  << global_coords[max_a0_node * 3 + 2] << ")\n";
    }

    const int step_0125 = 500;
    const int step_0500 = 2000;
    for (int step = 1; step <= step_0500; ++step) {
        const double time_s = step * kSolverDt;
        for (int dof = 0; dof < n_rank_dof; ++dof) {
            disp_tilde[dof] =
                disp[dof] + kSolverDt * vel[dof] + 0.5 * kSolverDt * kSolverDt * accel[dof];
        }
        eval_accel(disp_tilde, time_s, true, accel_new);
        for (int dof = 0; dof < n_rank_dof; ++dof) {
            disp[dof] = disp_tilde[dof];
            vel[dof] += 0.5 * kSolverDt * (accel[dof] + accel_new[dof]);
            accel[dof] = accel_new[dof];
        }

        if (step == step_0125 || step == step_0500) {
            const double cos_t = std::cos(kOmega * time_s);
            const double sin_t = std::sin(kOmega * time_s);
            std::vector<double> d_exact(n_rank_dof), v_exact(n_rank_dof);
            for (int dof = 0; dof < n_rank_dof; ++dof) {
                d_exact[dof] = disp_exact_0[dof] * cos_t;
                v_exact[dof] = -kOmega * disp_exact_0[dof] * sin_t;
            }
            const auto s_code = compute_element_stress_voigt(part, disp, deriv);
            std::vector<double> s_exact(total_local * 6, 0.0);
            for (size_t idx = 0; idx < total_local; ++idx) {
                const auto sv =
                    analytical_stress_voigt(part.coords[idx * 3 + 0], part.coords[idx * 3 + 1],
                                            part.coords[idx * 3 + 2], time_s);
                for (int comp = 0; comp < 6; ++comp) {
                    s_exact[idx * 6 + comp] = sv[comp];
                }
            }
            const double d_norm = (step == step_0500) ? vec_norm(d_exact) : vec_norm(d_exact);
            const double v_norm = (step == step_0500) ? vel_peak_norm : vec_norm(v_exact);
            const double s_norm = (step == step_0500) ? vec_norm(s_exact) : vec_norm(s_exact);
            size_t di = 0, vi = 0, si = 0;
            double da = 0.0, va = 0.0, sa = 0.0;
            const double d_err = relative_l2_with_loc(disp, d_exact, d_norm, di, da);
            const double v_err = relative_l2_with_loc(vel, v_exact, v_norm, vi, va);
            const double s_err = relative_l2_with_loc(s_code, s_exact, s_norm, si, sa);
            (void)disp_peak_norm;
            (void)stress_peak_norm;
            const bool ok = d_err <= kDynamicTol && v_err <= kDynamicTol && s_err <= kDynamicTol;
            all_ok = all_ok && ok;
            if (verbose) {
                const size_t s_node = si / 6;
                std::cout << "  " << (ok ? "PASS" : "FAIL") << " t=" << time_s << " s"
                          << " disp_err=" << d_err << " (node=" << di / 3 << ")"
                          << " vel_err=" << v_err << (step == step_0500 ? "[peak-norm]" : "")
                          << " (node=" << vi / 3 << ")"
                          << " stress_err=" << s_err << " (cell=" << s_node / kNodePerCell
                          << ", comp=" << si % 6 << ")\n";
            }
        }
    }

    // Optional: write exact C++ initial state restart_0.h5 for bit-identical free-evolution
    // production cross-check against sem_solver_elastic_mpi --resume.
    if (!write_init_dir.empty()) {
        sem::RestartWriter writer(write_init_dir + "/output", 0, part.n_local_cell, kNgll, true,
                                  part.n_rank_node);
        std::vector<sem::Real> zero_vel(n_rank_dof, 0.0);
        std::vector<sem::Real> zero_damp(n_rank_node, 0.0);
        writer.write(1, 0.0, disp_exact_0, zero_vel, accel_h0, zero_damp, nullptr);
        if (verbose) {
            std::cout << "  wrote bit-identical initial restart_0.h5 to " << write_init_dir
                      << "/output/restart_0.h5\n";
        }
        if (cross_check_dir.empty()) {
            return 0;
        }
    }

    // 3. Free-evolution (zero body force) cross-check against sem_solver_elastic_mpi --resume
    if (!cross_check_dir.empty()) {
        // Read the exact partition_0.h5 used by sem_solver_elastic_mpi so geometry & mass are
        // bit-identical between driver and production solver.
        const sem::RankData cross_part =
            sem::read_partition(cross_check_dir + "/partitions/partition_0.h5", 0);
        std::vector<double> cross_mass(cross_part.n_rank_node, 0.0);
        for (size_t idx = 0; idx < static_cast<size_t>(cross_part.n_local_cell) * kNodePerCell;
             ++idx) {
            cross_mass[cross_part.local_cell2rank_node[idx]] += cross_part.mass[idx];
        }
        auto eval_accel_cross = [&](const std::vector<sem::Real>& disp_vec,
                                    std::vector<sem::Real>& accel_out) {
            sem::gather_from_rank(disp_vec, cross_part.local_cell2rank_node,
                                  cross_part.n_local_cell, kNodePerCell, local_cell_disp);
            std::fill(local_cell_res.begin(), local_cell_res.end(), 0.0);
            sem::compute_element_residual(
                cross_part.n_local_cell, cross_part.dxi_dx.data(), cross_part.jacobian.data(),
                cross_part.lambda_.data(), cross_part.mu_.data(), deriv.data(),
                gll_weights_1d.data(), kNgll, local_cell_disp.data(), local_cell_res.data());
            std::fill(rank_res.begin(), rank_res.end(), 0.0);
            sem::scatter_to_rank(local_cell_res, cross_part.local_cell2rank_node,
                                 cross_part.n_local_cell, kNodePerCell, rank_res);
            accel_out.resize(n_rank_dof);
            for (int dof = 0; dof < n_rank_dof; ++dof) {
                accel_out[dof] = rank_res[dof] / cross_mass[dof / 3];
            }
        };

        disp = disp_exact_0;
        vel.assign(n_rank_dof, 0.0);
        accel = accel_h0;
        for (int step = 1; step <= step_0500; ++step) {
            for (int dof = 0; dof < n_rank_dof; ++dof) {
                disp_tilde[dof] =
                    disp[dof] + kSolverDt * vel[dof] + (0.5 * kSolverDt * kSolverDt) * accel[dof];
            }
            eval_accel_cross(disp_tilde, accel_new);
            for (int dof = 0; dof < n_rank_dof; ++dof) {
                const double acc_old = accel[dof];
                disp[dof] += kSolverDt * vel[dof] + kSolverDt * kSolverDt * (0.5 * acc_old);
                vel[dof] += kSolverDt * (0.5 * acc_old + 0.5 * accel_new[dof]);
                accel[dof] = accel_new[dof];
            }
            if (step == step_0125 || step == step_0500) {
                const int prod_step = 1 + step;
                const std::string rec_path =
                    cross_check_dir + "/output/record_0_" + std::to_string(prod_step) + ".h5";
                const auto p_disp = read_h5_double(rec_path, "/displacement");
                const auto p_vel = read_h5_double(rec_path, "/velocity");
                const auto p_acc = read_h5_double(rec_path, "/acceleration");
                const auto p_stress = read_h5_double(rec_path, "/stress");
                const auto c_stress = compute_element_stress_voigt(cross_part, disp, deriv);
                size_t dummy_i = 0;
                double dummy_a = 0.0;
                const double e_d =
                    relative_l2_with_loc(disp, p_disp, vec_norm(p_disp), dummy_i, dummy_a);
                const double e_v =
                    relative_l2_with_loc(vel, p_vel, vec_norm(p_vel), dummy_i, dummy_a);
                const double e_a =
                    relative_l2_with_loc(accel, p_acc, vec_norm(p_acc), dummy_i, dummy_a);
                const double e_s =
                    relative_l2_with_loc(c_stress, p_stress, vec_norm(p_stress), dummy_i, dummy_a);
                const bool ok = e_d <= kCrossCheckTol && e_v <= kCrossCheckTol &&
                                e_a <= kCrossCheckTol && e_s <= kCrossCheckTol;
                all_ok = all_ok && ok;
                if (verbose) {
                    std::cout << "  " << (ok ? "PASS" : "FAIL")
                              << " free-evolution cross-check t=" << (step * kSolverDt)
                              << " (step=" << prod_step << ", tol=" << kCrossCheckTol << "):"
                              << " disp=" << e_d << " vel=" << e_v << " acc=" << e_a
                              << " stress=" << e_s << "\n";
                }
            }
        }
    }

    if (verbose) {
        std::cout << "  verdict=" << (all_ok ? "PASS" : "FAIL") << "\n";
    }
    return all_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    bool verify_mms = false;
    std::string cross_check_dir;
    std::string write_init_dir;
    for (int idx = 1; idx < argc; ++idx) {
        const std::string arg = argv[idx];
        if (arg == "--verify-mms") {
            verify_mms = true;
        } else if (arg == "--cross-check-dir" && idx + 1 < argc) {
            cross_check_dir = argv[++idx];
        } else if (arg == "--write-init-dir" && idx + 1 < argc) {
            write_init_dir = argv[++idx];
            verify_mms = true;
        }
    }
    if (verify_mms) {
        try {
            return run_mms_verification(cross_check_dir, write_init_dir, true);
        } catch (const std::exception& exc) {
            std::cerr << "ERROR: " << exc.what() << "\n";
            return 1;
        }
    }
    return Catch::Session().run(argc, argv);
}

TEST_CASE("Variable-coefficient order-5 elastic MMS satisfies initial and dynamic bounds",
          "[mms][elastic]") {
#ifdef SEM_DOUBLE_PRECISION
    REQUIRE(run_mms_verification("", "", false) == 0);
#else
    SKIP("Group 6 MMS requires FP64 precision");
#endif
}
