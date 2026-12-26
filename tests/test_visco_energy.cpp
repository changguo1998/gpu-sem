// tests/test_visco_energy.cpp — Group 4B (SLS material point) & 4C (periodic standing wave).
//
// Part 4B: Tests three-mechanism SLS constitutive update (SLS::precompute_sls_coefficients &
//   SLS::apply_sls_attenuation) against exact analytical piecewise-linear Maxwell branch ODE
//   integrals for pure shear, pure bulk, and mixed 3D strain paths (ramp-hold-unload-hold).
//   Verifies stress and branch-state relative peak error <= 1e-8, non-negative dissipation,
//   and exact work == Delta(stored) + cumulative dissipation.
//
// Part 4C (CLI mode --verify-4c <work_dir>):
//   Reads periodic-topology viscoelastic partition_0.h5 written for Q_mu=25, Q_kappa=35, f0=2 Hz.
//   Runs pure initial velocity P and S standing waves at dt_coarse and dt_fine calling
//   SLS::precompute_sls_coefficients, gather_from_rank, sem_visco::compute_element_residual,
//   and scatter_to_rank. Checks global energy balance <= 1e-3 and error reduction under dt/2.
//   Also cross-checks final displacement, velocity, acceleration, rmemory_sls, and sls_strain_old
//   against bin-fp64/sem_solver_viscoelastic_mpi --resume (pre-registered tolerance <= 1e-13).

#define CATCH_CONFIG_RUNNER
#include <hdf5.h>

#include <algorithm>
#include <array>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "sem/assembly.hpp"
#include "sem/attenuation.hpp"
#include "sem/element.hpp"
#include "sem/gll.hpp"
#include "sem/io.hpp"
#include "sem/kernel_helpers.hpp"
#include "sem/restart.hpp"
#include "sem/types.hpp"

namespace {

// Exact parameters from preprocess.attenuation.compute_tau_from_q for Q_mu=25, Q_kappa=35, f0=2 Hz
constexpr double kTauSigma[SLS::N_SLS] = {1.5915494309189535, 0.20546814802049992,
                                          0.026525823848649224};
constexpr double kTauEpsMu[SLS::N_SLS] = {1.9083064373717527, 0.2384590825132122,
                                          0.03250943900630958};
constexpr double kTauEpsKappa[SLS::N_SLS] = {1.8160960904092878, 0.2284574905353373,
                                             0.030618598069544443};
constexpr double kUnrelaxedMuScale = 1.0667891642607414;
constexpr double kUnrelaxedKappaScale = 1.0472759858534475;

constexpr double kDensityRef = 2500.0;
constexpr double kVpRef = 4000.0;
constexpr double kVsRef = 2300.0;
constexpr double kPeakTol4B = 1.0e-8;
constexpr double kEnergyTol4C = 1.0e-3;
constexpr double kCrossCheckTol = 1.0e-13;

struct SlsBranchParams {
    double mu_unrelaxed = 0.0;
    double kappa_unrelaxed = 0.0;
    double lambda_unrelaxed = 0.0;
    double mu_relaxed = 0.0;
    double kappa_relaxed = 0.0;
    double tau_sigma[SLS::N_SLS] = {};
    double weight_mu[SLS::N_SLS] = {};
    double weight_kappa[SLS::N_SLS] = {};
    double branch_shear[SLS::N_SLS] = {};      // 2 * mu_U * w_mu_l
    double branch_vol_ortho[SLS::N_SLS] = {};  // 3 * kappa_U * w_kappa_l
    double eq_shear = 0.0;                     // 2 * mu_R
    double eq_vol_ortho = 0.0;                 // 3 * kappa_R
};

SlsBranchParams build_branch_params(const double tau_sigma[SLS::N_SLS],
                                    const double tau_eps_mu[SLS::N_SLS],
                                    const double tau_eps_kappa[SLS::N_SLS], double mu_unrelaxed,
                                    double kappa_unrelaxed) {
    SlsBranchParams params;
    params.mu_unrelaxed = mu_unrelaxed;
    params.kappa_unrelaxed = kappa_unrelaxed;
    params.lambda_unrelaxed = kappa_unrelaxed - 2.0 * mu_unrelaxed / 3.0;

    double ratio_sum_mu = 0.0;
    double ratio_sum_kappa = 0.0;
    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
        params.tau_sigma[mechanism] = tau_sigma[mechanism];
        ratio_sum_mu += tau_eps_mu[mechanism] / tau_sigma[mechanism];
        ratio_sum_kappa += tau_eps_kappa[mechanism] / tau_sigma[mechanism];
    }
    double sum_w_mu = 0.0;
    double sum_w_kappa = 0.0;
    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
        params.weight_mu[mechanism] =
            (tau_eps_mu[mechanism] / tau_sigma[mechanism] - 1.0) / ratio_sum_mu;
        params.weight_kappa[mechanism] =
            (tau_eps_kappa[mechanism] / tau_sigma[mechanism] - 1.0) / ratio_sum_kappa;
        sum_w_mu += params.weight_mu[mechanism];
        sum_w_kappa += params.weight_kappa[mechanism];
        params.branch_shear[mechanism] = 2.0 * mu_unrelaxed * params.weight_mu[mechanism];
        params.branch_vol_ortho[mechanism] =
            3.0 * kappa_unrelaxed * params.weight_kappa[mechanism];
    }
    params.mu_relaxed = mu_unrelaxed * (1.0 - sum_w_mu);
    params.kappa_relaxed = kappa_unrelaxed * (1.0 - sum_w_kappa);
    params.eq_shear = 2.0 * params.mu_relaxed;
    params.eq_vol_ortho = 3.0 * params.kappa_relaxed;
    return params;
}

// Orthonormal 6D symmetric tensor basis under Frobenius inner product A:B = sum A_ij B_ij:
//   mode 0: E_0 = diag(1, 1, 1) / sqrt(3)             -> volumetric (modulus 3*kappa)
//   mode 1: E_1 = diag(1, -1, 0) / sqrt(2)            -> deviatoric (modulus 2*mu)
//   mode 2: E_2 = diag(1, 1, -2) / sqrt(6)            -> deviatoric (modulus 2*mu)
//   mode 3: E_3 = (e_x e_y^T + e_y e_x^T) / sqrt(2)   -> deviatoric (modulus 2*mu)
//   mode 4: E_4 = (e_x e_z^T + e_z e_x^T) / sqrt(2)   -> deviatoric (modulus 2*mu)
//   mode 5: E_5 = (e_y e_z^T + e_z e_y^T) / sqrt(2)   -> deviatoric (modulus 2*mu)
std::array<double, 6> tensor_to_ortho(const double tensor[3][3]) {
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
    const double inv_sqrt6 = 1.0 / std::sqrt(6.0);
    return {
        (tensor[0][0] + tensor[1][1] + tensor[2][2]) * inv_sqrt3,
        (tensor[0][0] - tensor[1][1]) * inv_sqrt2,
        (tensor[0][0] + tensor[1][1] - 2.0 * tensor[2][2]) * inv_sqrt6,
        (tensor[0][1] + tensor[1][0]) * inv_sqrt2,
        (tensor[0][2] + tensor[2][0]) * inv_sqrt2,
        (tensor[1][2] + tensor[2][1]) * inv_sqrt2,
    };
}

void ortho_to_tensor(const std::array<double, 6>& coeffs, double tensor[3][3]) {
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
    const double inv_sqrt6 = 1.0 / std::sqrt(6.0);
    tensor[0][0] = coeffs[0] * inv_sqrt3 + coeffs[1] * inv_sqrt2 + coeffs[2] * inv_sqrt6;
    tensor[1][1] = coeffs[0] * inv_sqrt3 - coeffs[1] * inv_sqrt2 + coeffs[2] * inv_sqrt6;
    tensor[2][2] = coeffs[0] * inv_sqrt3 - 2.0 * coeffs[2] * inv_sqrt6;
    tensor[0][1] = tensor[1][0] = coeffs[3] * inv_sqrt2;
    tensor[0][2] = tensor[2][0] = coeffs[4] * inv_sqrt2;
    tensor[1][2] = tensor[2][1] = coeffs[5] * inv_sqrt2;
}

// Convert code memory stress R_l (stored in rmemory_sls) at one node and mechanism
// to orthonormal Maxwell branch stress q_l = DeltaC_l * eps - R_l.
std::array<double, 6> memory_to_branch_ortho(const SlsBranchParams& params,
                                             const std::array<double, 6>& strain_ortho,
                                             const sem::Real* rmemory_sls, size_t node_idx,
                                             int mechanism) {
    const double r_dev_xx =
        rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, SLS::DEVIATORIC_XX)];
    const double r_dev_yy =
        rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, SLS::DEVIATORIC_YY)];
    const double r_dev_zz = -(r_dev_xx + r_dev_yy);
    const double r_trace = rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, SLS::TRACE)];
    const double r_xy = rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, SLS::XY)];
    const double r_xz = rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, SLS::XZ)];
    const double r_yz = rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, SLS::YZ)];
    const double mem_tensor[3][3] = {
        {r_dev_xx + r_trace, r_xy, r_xz},
        {r_xy, r_dev_yy + r_trace, r_yz},
        {r_xz, r_yz, r_dev_zz + r_trace},
    };
    const auto mem_ortho = tensor_to_ortho(mem_tensor);
    std::array<double, 6> branch_ortho{};
    branch_ortho[0] = params.branch_vol_ortho[mechanism] * strain_ortho[0] - mem_ortho[0];
    for (int mode = 1; mode < 6; ++mode) {
        branch_ortho[mode] = params.branch_shear[mechanism] * strain_ortho[mode] - mem_ortho[mode];
    }
    return branch_ortho;
}

double stored_energy_density(const SlsBranchParams& params,
                             const std::array<double, 6>& strain_ortho,
                             const std::array<std::array<double, 6>, SLS::N_SLS>& branch_q) {
    double energy = 0.5 * params.eq_vol_ortho * strain_ortho[0] * strain_ortho[0];
    for (int mode = 1; mode < 6; ++mode) {
        energy += 0.5 * params.eq_shear * strain_ortho[mode] * strain_ortho[mode];
    }
    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
        if (params.branch_vol_ortho[mechanism] > 0.0) {
            energy += 0.5 * branch_q[mechanism][0] * branch_q[mechanism][0] /
                      params.branch_vol_ortho[mechanism];
        }
        if (params.branch_shear[mechanism] > 0.0) {
            for (int mode = 1; mode < 6; ++mode) {
                energy += 0.5 * branch_q[mechanism][mode] * branch_q[mechanism][mode] /
                          params.branch_shear[mechanism];
            }
        }
    }
    return energy;
}

double dissipation_rate_density(const SlsBranchParams& params,
                                const std::array<std::array<double, 6>, SLS::N_SLS>& branch_q) {
    double rate = 0.0;
    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
        const double tau_s = params.tau_sigma[mechanism];
        if (params.branch_vol_ortho[mechanism] > 0.0) {
            rate += branch_q[mechanism][0] * branch_q[mechanism][0] /
                    (tau_s * params.branch_vol_ortho[mechanism]);
        }
        if (params.branch_shear[mechanism] > 0.0) {
            for (int mode = 1; mode < 6; ++mode) {
                rate += branch_q[mechanism][mode] * branch_q[mechanism][mode] /
                        (tau_s * params.branch_shear[mechanism]);
            }
        }
    }
    return rate;
}

// Exact integral of branch ODE dissipation over [0, dt] for constant strain rate.
double exact_step_dissipation(double q_start, double q_inf, double tau_s, double delta_c,
                              double step_dt) {
    if (delta_c <= 0.0)
        return 0.0;
    const double decay = std::exp(-step_dt / tau_s);
    const double diff = q_start - q_inf;
    const double int_q2 = q_inf * q_inf * step_dt + 2.0 * q_inf * diff * tau_s * (1.0 - decay) +
                          diff * diff * 0.5 * tau_s * (1.0 - decay * decay);
    return int_q2 / (tau_s * delta_c);
}

// Piecewise-linear loading scalar s(t):
//   [0, 0.1] ramp 0 -> 1e-5; [0.1, 0.3] hold 1e-5; [0.3, 0.4] unload -> 0; [0.4, 1.0] hold 0
double loading_scalar(double time_s) {
    const double peak = 1.0e-5;
    if (time_s <= 0.0)
        return 0.0;
    if (time_s <= 0.1)
        return peak * (time_s / 0.1);
    if (time_s <= 0.3)
        return peak;
    if (time_s <= 0.4)
        return peak * ((0.4 - time_s) / 0.1);
    return 0.0;
}

struct MaterialPointResult {
    std::string name;
    double stress_rel_peak_err = 0.0;
    double branch_rel_peak_err = 0.0;
    double min_step_dissipation = std::numeric_limits<double>::infinity();
    double max_step_dissipation = -std::numeric_limits<double>::infinity();
    double total_work = 0.0;
    double final_stored = 0.0;
    double total_dissipation = 0.0;
    double energy_balance_rel_err = 0.0;
    double max_stress_peak = 0.0;
    int max_stress_step = -1;
};

MaterialPointResult run_material_point_path(const std::string& name,
                                            const double direction_tensor[3][3],
                                            const SlsBranchParams& params,
                                            const double tau_sigma[SLS::N_SLS],
                                            const double tau_eps_mu[SLS::N_SLS],
                                            const double tau_eps_kappa[SLS::N_SLS]) {
    const double solver_dt = 1.0e-4;
    const int nsteps = 10000;  // t = 0 .. 1.0 s

    sem::Real tau_sigma_r[SLS::N_SLS];
    sem::Real tau_eps_mu_r[SLS::N_SLS];
    sem::Real tau_eps_kappa_r[SLS::N_SLS];
    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
        tau_sigma_r[mechanism] = tau_sigma[mechanism];
        tau_eps_mu_r[mechanism] = tau_eps_mu[mechanism];
        tau_eps_kappa_r[mechanism] = tau_eps_kappa[mechanism];
    }

    sem::Real sls_decay[SLS::N_SLS] = {};
    sem::Real sls_forcing_mu[SLS::N_SLS * SLS::FORCING_WEIGHTS] = {};
    sem::Real sls_forcing_kappa[SLS::N_SLS * SLS::FORCING_WEIGHTS] = {};
    SLS::precompute_sls_coefficients(tau_sigma_r, tau_eps_mu_r, tau_eps_kappa_r, 1, solver_dt,
                                     sls_decay, sls_forcing_mu, sls_forcing_kappa);

    sem::Real rmemory_sls[SLS::MEMORY_PER_NODE] = {};
    sem::Real strain_old[SLS::VOIGT_COMPONENTS] = {};

    std::array<std::array<double, 6>, SLS::N_SLS> analytic_q{};
    std::array<double, 6> prev_strain_ortho{};
    double cum_work = 0.0;
    double cum_dissipation = 0.0;
    double max_stress_diff = 0.0;
    double max_stress_norm = 0.0;
    double max_branch_diff = 0.0;
    double max_branch_norm = 0.0;
    double max_balance_abs_err = 0.0;
    double min_step_diss = std::numeric_limits<double>::infinity();
    double max_step_diss = -std::numeric_limits<double>::infinity();
    int max_stress_step = -1;

    if (nsteps <= 0) {
        throw std::runtime_error("run_material_point_path requires nsteps > 0");
    }

    for (int step = 1; step <= nsteps; ++step) {
        const double time_s = step * solver_dt;
        const double scale = loading_scalar(time_s);
        sem::Real strain[3][3];
        double strain_d[3][3];
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                strain_d[row][col] = scale * direction_tensor[row][col];
                strain[row][col] = strain_d[row][col];
            }
        }
        const double trace_eps = strain_d[0][0] + strain_d[1][1] + strain_d[2][2];
        sem::Real stress_code[3][3];
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                stress_code[row][col] = 2.0 * params.mu_unrelaxed * strain[row][col];
            }
            stress_code[row][row] += params.lambda_unrelaxed * trace_eps;
        }
        SLS::apply_sls_attenuation(0, strain, trace_eps, params.lambda_unrelaxed,
                                   params.mu_unrelaxed, rmemory_sls, strain_old, sls_decay,
                                   sls_forcing_mu, sls_forcing_kappa, stress_code);
        stress_code[1][0] = stress_code[0][1];
        stress_code[2][0] = stress_code[0][2];
        stress_code[2][1] = stress_code[1][2];

        // Independent exact piecewise-linear Maxwell branch integration
        const auto strain_ortho = tensor_to_ortho(strain_d);
        double step_work = 0.0;
        double step_diss = 0.0;
        std::array<double, 6> analytic_stress_ortho{};
        for (int mode = 0; mode < 6; ++mode) {
            const double rate = (strain_ortho[mode] - prev_strain_ortho[mode]) / solver_dt;
            const double eq_mod = (mode == 0) ? params.eq_vol_ortho : params.eq_shear;
            step_work += eq_mod * 0.5 *
                         (strain_ortho[mode] * strain_ortho[mode] -
                          prev_strain_ortho[mode] * prev_strain_ortho[mode]);
            analytic_stress_ortho[mode] = eq_mod * strain_ortho[mode];
            for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
                const double tau_s = params.tau_sigma[mechanism];
                const double delta_c = (mode == 0) ? params.branch_vol_ortho[mechanism]
                                                   : params.branch_shear[mechanism];
                const double decay = std::exp(-solver_dt / tau_s);
                const double q_start = analytic_q[mechanism][mode];
                const double q_inf = tau_s * delta_c * rate;
                const double q_end = q_inf + (q_start - q_inf) * decay;
                step_work +=
                    rate * (q_inf * solver_dt + (q_start - q_inf) * tau_s * (1.0 - decay));
                step_diss += exact_step_dissipation(q_start, q_inf, tau_s, delta_c, solver_dt);
                analytic_q[mechanism][mode] = q_end;
                analytic_stress_ortho[mode] += q_end;
            }
        }
        cum_work += step_work;
        cum_dissipation += step_diss;
        min_step_diss = std::min(min_step_diss, step_diss);
        max_step_diss = std::max(max_step_diss, step_diss);

        double stress_analytic[3][3];
        ortho_to_tensor(analytic_stress_ortho, stress_analytic);

        double stress_diff_sq = 0.0;
        double stress_norm_sq = 0.0;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                const double diff = stress_code[row][col] - stress_analytic[row][col];
                stress_diff_sq += diff * diff;
                stress_norm_sq += stress_analytic[row][col] * stress_analytic[row][col];
            }
        }
        if (std::sqrt(stress_diff_sq) > max_stress_diff) {
            max_stress_diff = std::sqrt(stress_diff_sq);
            max_stress_step = step;
        }
        max_stress_norm = std::max(max_stress_norm, std::sqrt(stress_norm_sq));

        std::array<std::array<double, 6>, SLS::N_SLS> code_branch_q{};
        double branch_diff_sq = 0.0;
        double branch_norm_sq = 0.0;
        for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
            code_branch_q[mechanism] =
                memory_to_branch_ortho(params, strain_ortho, rmemory_sls, 0, mechanism);
            for (int mode = 0; mode < 6; ++mode) {
                const double diff = code_branch_q[mechanism][mode] - analytic_q[mechanism][mode];
                branch_diff_sq += diff * diff;
                branch_norm_sq += analytic_q[mechanism][mode] * analytic_q[mechanism][mode];
            }
        }
        max_branch_diff = std::max(max_branch_diff, std::sqrt(branch_diff_sq));
        max_branch_norm = std::max(max_branch_norm, std::sqrt(branch_norm_sq));

        const double stored_code = stored_energy_density(params, strain_ortho, code_branch_q);
        const double bal_err = std::abs(cum_work - (stored_code + cum_dissipation));
        max_balance_abs_err = std::max(max_balance_abs_err, bal_err);

        prev_strain_ortho = strain_ortho;
    }

    std::array<std::array<double, 6>, SLS::N_SLS> final_q{};
    std::array<double, 6> zero_strain{};
    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
        final_q[mechanism] =
            memory_to_branch_ortho(params, zero_strain, rmemory_sls, 0, mechanism);
    }

    MaterialPointResult res;
    res.name = name;
    res.max_stress_peak = max_stress_norm;
    res.max_stress_step = max_stress_step;
    res.stress_rel_peak_err = max_stress_diff / max_stress_norm;
    res.branch_rel_peak_err = max_branch_diff / max_branch_norm;
    res.min_step_dissipation = min_step_diss;
    res.max_step_dissipation = max_step_diss;
    res.total_work = cum_work;
    res.final_stored = stored_energy_density(params, zero_strain, final_q);
    res.total_dissipation = cum_dissipation;
    res.energy_balance_rel_err = max_balance_abs_err / cum_dissipation;
    return res;
}

template <typename CandT, typename RefT>
double relative_l2(const std::vector<CandT>& candidate, const std::vector<RefT>& reference) {
    if (candidate.size() != reference.size() || candidate.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t idx = 0; idx < reference.size(); ++idx) {
        const double cand_val = static_cast<double>(candidate[idx]);
        const double ref_val = static_cast<double>(reference[idx]);
        if (!std::isfinite(cand_val) || !std::isfinite(ref_val)) {
            return std::numeric_limits<double>::infinity();
        }
        const double diff = cand_val - ref_val;
        diff_sq += diff * diff;
        ref_sq += ref_val * ref_val;
    }
    return std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1.0e-300);
}

std::vector<double> read_h5_double_vector(const std::string& path, const char* dataset_name) {
    hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("Cannot open HDF5 file: " + path);
    }
    auto data = sem::read_dataset_double(file_id, dataset_name);
    H5Fclose(file_id);
    return std::vector<double>(data.begin(), data.end());
}

void compute_element_strains(const sem::RankData& part, const std::vector<sem::Real>& disp_local,
                             const std::vector<sem::Real>& derivative_matrix,
                             std::vector<std::array<double, 6>>& strain_ortho_all) {
    const int ngll = part.ngll;
    const int n_node = ngll * ngll * ngll;
    const size_t total_nodes = static_cast<size_t>(part.n_local_cell) * n_node;
    strain_ortho_all.resize(total_nodes);
    for (int cell = 0; cell < part.n_local_cell; ++cell) {
        const size_t cell_base = static_cast<size_t>(cell) * n_node;
        const sem::Real* cell_disp = disp_local.data() + cell_base * 3;
        for (int i = 0; i < ngll; ++i) {
            for (int j = 0; j < ngll; ++j) {
                for (int k = 0; k < ngll; ++k) {
                    const int node_idx = (i * ngll + j) * ngll + k;
                    const size_t global_idx = cell_base + node_idx;
                    sem::Real dudxi[3], dudeta[3], dudzeta[3];
                    sem::compute_reference_gradient(i, j, k, ngll, derivative_matrix.data(),
                                                    cell_disp, dudxi, dudeta, dudzeta);
                    sem::Real disp_grad[3][3];
                    sem::transform_to_physical(dudxi, dudeta, dudzeta,
                                               &part.dxi_dx[global_idx * 9], disp_grad);
                    sem::Real strain[3][3];
                    sem::compute_strain_tensor(disp_grad, strain);
                    const double strain_d[3][3] = {
                        {strain[0][0], strain[0][1], strain[0][2]},
                        {strain[1][0], strain[1][1], strain[1][2]},
                        {strain[2][0], strain[2][1], strain[2][2]},
                    };
                    strain_ortho_all[global_idx] = tensor_to_ortho(strain_d);
                }
            }
        }
    }
}

struct StandingWaveResult {
    double initial_energy = 0.0;
    double final_kinetic = 0.0;
    double final_stored = 0.0;
    double final_dissipation = 0.0;
    double max_balance_rel_err = 0.0;
    double min_step_dissipation = std::numeric_limits<double>::infinity();
    double max_step_dissipation = -std::numeric_limits<double>::infinity();
    std::vector<sem::Real> displacement;
    std::vector<sem::Real> velocity;
    std::vector<sem::Real> acceleration;
    std::vector<sem::Real> rmemory_sls;
    std::vector<sem::Real> strain_old;
};

StandingWaveResult run_periodic_sls_wave(
    const sem::RankData& base_part, int wave_component, double domain_length_m, double solver_dt,
    int n_intervals, const std::vector<sem::Real>* init_velocity_override = nullptr) {
    sem::RankData part = base_part;
    const int ngll = part.ngll;
    const int n_node = ngll * ngll * ngll;
    const int n_rank_node = part.n_rank_node;
    const int n_rank_dof = n_rank_node * 3;
    const size_t total_local_nodes = static_cast<size_t>(part.n_local_cell) * n_node;

    const auto gll_nodes_1d = sem::gll_nodes(ngll - 1);
    const auto gll_weights_1d = sem::gll_weights(ngll - 1, gll_nodes_1d);
    const auto derivative_matrix = sem::gll_derivative_matrix(ngll - 1, gll_nodes_1d);

    std::vector<double> rank_node_mass(n_rank_node, 0.0);
    for (size_t idx = 0; idx < total_local_nodes; ++idx) {
        rank_node_mass[part.local_cell2rank_node[idx]] += part.mass[idx];
    }

    part.rmemory_sls.assign(total_local_nodes * SLS::MEMORY_PER_NODE, 0.0);
    part.strain_old.assign(total_local_nodes * SLS::VOIGT_COMPONENTS, 0.0);
    part.sls_decay.assign(total_local_nodes * SLS::N_SLS, 0.0);
    part.sls_forcing_mu.assign(total_local_nodes * SLS::N_SLS * SLS::FORCING_WEIGHTS, 0.0);
    part.sls_forcing_kappa.assign(total_local_nodes * SLS::N_SLS * SLS::FORCING_WEIGHTS, 0.0);

    SLS::precompute_sls_coefficients(
        part.tau_sigma.data(), part.tau_epsilon_mu.data(), part.tau_epsilon_kappa.data(),
        static_cast<int>(total_local_nodes), solver_dt, part.sls_decay.data(),
        part.sls_forcing_mu.data(), part.sls_forcing_kappa.data());

    // Precompute per-node Maxwell branch parameters.
    std::vector<SlsBranchParams> node_params(total_local_nodes);
    std::vector<double> node_quad_weight(total_local_nodes, 0.0);
    for (int cell = 0; cell < part.n_local_cell; ++cell) {
        for (int i = 0; i < ngll; ++i) {
            for (int j = 0; j < ngll; ++j) {
                for (int k = 0; k < ngll; ++k) {
                    const size_t flat_idx = static_cast<size_t>(cell) * n_node +
                                            static_cast<size_t>((i * ngll + j) * ngll + k);
                    double tau_s[SLS::N_SLS], tau_em[SLS::N_SLS], tau_ek[SLS::N_SLS];
                    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
                        const size_t off = SLS::tau_offset(flat_idx, mechanism);
                        tau_s[mechanism] = part.tau_sigma[off];
                        tau_em[mechanism] = part.tau_epsilon_mu[off];
                        tau_ek[mechanism] = part.tau_epsilon_kappa[off];
                    }
                    const double mu_u = part.mu_[flat_idx];
                    const double kappa_u = part.lambda_[flat_idx] + 2.0 * mu_u / 3.0;
                    node_params[flat_idx] =
                        build_branch_params(tau_s, tau_em, tau_ek, mu_u, kappa_u);
                    node_quad_weight[flat_idx] = static_cast<double>(gll_weights_1d[i]) *
                                                 static_cast<double>(gll_weights_1d[j]) *
                                                 static_cast<double>(gll_weights_1d[k]) *
                                                 static_cast<double>(part.jacobian[flat_idx]);
                }
            }
        }
    }

    std::vector<sem::Real> displacement(n_rank_dof, 0.0);
    std::vector<sem::Real> velocity(n_rank_dof, 0.0);
    std::vector<sem::Real> acceleration(n_rank_dof, 0.0);
    std::vector<sem::Real> displacement_tilde(n_rank_dof, 0.0);
    std::vector<sem::Real> residual(n_rank_dof, 0.0);
    std::vector<sem::Real> local_cell_disp(total_local_nodes * 3, 0.0);
    std::vector<sem::Real> local_cell_residual(total_local_nodes * 3, 0.0);

    // Pure initial velocity standing wave (u=0, strain=0, rmemory=0, a=0).
    // If an exact initial restart velocity vector is provided, use it bit-identically
    // so driver-vs-production cross-checks have zero Python-vs-C++ initial-state drift.
    if (init_velocity_override != nullptr &&
        init_velocity_override->size() == static_cast<size_t>(n_rank_dof)) {
        velocity = *init_velocity_override;
    } else {
        const double wavenumber = 2.0 * M_PI / domain_length_m;
        const double v_amp = 1.0e-3;
        for (size_t idx = 0; idx < total_local_nodes; ++idx) {
            const int rank_node = part.local_cell2rank_node[idx];
            const double coord_x = part.coords[idx * 3 + 0];
            velocity[rank_node * 3 + wave_component] = v_amp * std::sin(wavenumber * coord_x);
        }
    }

    auto compute_kinetic = [&](const std::vector<sem::Real>& vel_vec) {
        double kin = 0.0;
        for (int node_id = 0; node_id < n_rank_node; ++node_id) {
            const double mass_val = rank_node_mass[node_id];
            for (int comp = 0; comp < 3; ++comp) {
                const double vcomp = vel_vec[node_id * 3 + comp];
                kin += 0.5 * mass_val * vcomp * vcomp;
            }
        }
        return kin;
    };

    const double initial_energy = compute_kinetic(velocity);
    double cum_dissipation = 0.0;
    double prev_diss_rate = 0.0;
    double max_balance_rel_err = 0.0;
    double min_step_diss = std::numeric_limits<double>::infinity();
    double max_step_diss = -std::numeric_limits<double>::infinity();
    double final_stored = 0.0;
    if (n_intervals <= 0) {
        throw std::runtime_error("run_periodic_sls_wave requires n_intervals > 0");
    }
    std::vector<std::array<double, 6>> strain_ortho_all;
    std::vector<std::array<std::array<double, 6>, SLS::N_SLS>> prev_branch_q(total_local_nodes);
    std::vector<std::array<double, 6>> prev_strain_ortho(total_local_nodes);

    for (int step = 0; step < n_intervals; ++step) {
        // Newmark explicit predict (beta=0), matching solver.cpp parenthesization exactly.
        for (int dof = 0; dof < n_rank_dof; ++dof) {
            displacement_tilde[dof] = displacement[dof] + solver_dt * velocity[dof] +
                                      (0.5 * solver_dt * solver_dt) * acceleration[dof];
        }
        sem::gather_from_rank(displacement_tilde, part.local_cell2rank_node, part.n_local_cell,
                              n_node, local_cell_disp);
        std::fill(local_cell_residual.begin(), local_cell_residual.end(), 0.0);
        sem::compute_element_residual(
            part.n_local_cell, part.dxi_dx.data(), part.jacobian.data(), part.lambda_.data(),
            part.mu_.data(), derivative_matrix.data(), gll_weights_1d.data(), ngll,
            local_cell_disp.data(), local_cell_residual.data(), nullptr, nullptr, nullptr,
            part.rmemory_sls.data(), part.strain_old.data(), part.sls_decay.data(),
            part.sls_forcing_mu.data(), part.sls_forcing_kappa.data(), true);
        std::fill(residual.begin(), residual.end(), 0.0);
        sem::scatter_to_rank(local_cell_residual, part.local_cell2rank_node, part.n_local_cell,
                             n_node, residual);

        // Newmark explicit correct (beta=0, gamma=0.5), matching solver.cpp exactly.
        for (int dof = 0; dof < n_rank_dof; ++dof) {
            const double mass_val = rank_node_mass[dof / 3];
            const double acc_old = acceleration[dof];
            const double acc_new = residual[dof] / mass_val;
            displacement[dof] +=
                solver_dt * velocity[dof] + solver_dt * solver_dt * (0.5 * acc_old);
            velocity[dof] += solver_dt * (0.5 * acc_old + 0.5 * acc_new);
            acceleration[dof] = acc_new;
        }

        // Compute stored free energy and exact intra-step branch dissipation using updated state
        compute_element_strains(part, local_cell_disp, derivative_matrix, strain_ortho_all);
        double stored_energy = 0.0;
        double curr_diss_rate = 0.0;
        double step_diss = 0.0;
        for (size_t idx = 0; idx < total_local_nodes; ++idx) {
            std::array<std::array<double, 6>, SLS::N_SLS> branch_q{};
            for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
                branch_q[mechanism] =
                    memory_to_branch_ortho(node_params[idx], strain_ortho_all[idx],
                                           part.rmemory_sls.data(), idx, mechanism);
                const double tau_s = node_params[idx].tau_sigma[mechanism];
                for (int mode = 0; mode < 6; ++mode) {
                    const double delta_c = (mode == 0)
                                               ? node_params[idx].branch_vol_ortho[mechanism]
                                               : node_params[idx].branch_shear[mechanism];
                    const double rate =
                        (strain_ortho_all[idx][mode] - prev_strain_ortho[idx][mode]) / solver_dt;
                    const double q_inf = tau_s * delta_c * rate;
                    step_diss += node_quad_weight[idx] *
                                 exact_step_dissipation(prev_branch_q[idx][mechanism][mode], q_inf,
                                                        tau_s, delta_c, solver_dt);
                }
            }
            stored_energy +=
                node_quad_weight[idx] *
                stored_energy_density(node_params[idx], strain_ortho_all[idx], branch_q);
            curr_diss_rate +=
                node_quad_weight[idx] * dissipation_rate_density(node_params[idx], branch_q);
            prev_branch_q[idx] = branch_q;
            prev_strain_ortho[idx] = strain_ortho_all[idx];
        }
        cum_dissipation += step_diss;
        min_step_diss = std::min(min_step_diss, step_diss);
        max_step_diss = std::max(max_step_diss, step_diss);
        prev_diss_rate = curr_diss_rate;
        (void)prev_diss_rate;

        const double kinetic_energy = compute_kinetic(velocity);
        final_stored = stored_energy;
        const double balance_rel_err =
            std::abs(kinetic_energy + stored_energy + cum_dissipation - initial_energy) /
            initial_energy;
        max_balance_rel_err = std::max(max_balance_rel_err, balance_rel_err);
    }

    StandingWaveResult out;
    out.initial_energy = initial_energy;
    out.final_kinetic = compute_kinetic(velocity);
    out.final_stored = final_stored;
    out.final_dissipation = cum_dissipation;
    out.max_balance_rel_err = max_balance_rel_err;
    out.min_step_dissipation = min_step_diss;
    out.max_step_dissipation = max_step_diss;
    out.displacement = std::move(displacement);
    out.velocity = std::move(velocity);
    out.acceleration = std::move(acceleration);
    out.rmemory_sls = std::move(part.rmemory_sls);
    out.strain_old = std::move(part.strain_old);
    return out;
}

int run_cli_4c(const std::string& work_dir, int wave_component, double domain_length_m,
               double dt_coarse, double dt_fine, double duration_s, int compare_step) {
    const sem::RankData part = sem::read_partition(work_dir + "/partitions/partition_0.h5", 0);
    if (part.has_cpml || !part.has_attenuation) {
        std::cerr << "FAIL: Group 4C requires has_attenuation=true and has_cpml=false\n";
        return 1;
    }
    for (sem::Real damp_val : part.pml_damping) {
        if (damp_val != 0.0) {
            std::cerr << "FAIL: Non-zero legacy damping detected\n";
            return 1;
        }
    }

    std::vector<sem::Real> init_velocity_exact;
    const std::string init_state_dir = work_dir + "/init_state";
    if (std::filesystem::exists(init_state_dir + "/restart_0.h5")) {
        const sem::RestartState init_rs = sem::read_restart(init_state_dir, 0);
        init_velocity_exact = init_rs.velocity;
    }
    const std::vector<sem::Real>* init_vel_ptr =
        init_velocity_exact.empty() ? nullptr : &init_velocity_exact;

    const int n_coarse = static_cast<int>(std::llround(duration_s / dt_coarse));
    const int n_fine = static_cast<int>(std::llround(duration_s / dt_fine));
    const auto res_coarse = run_periodic_sls_wave(part, wave_component, domain_length_m, dt_coarse,
                                                  n_coarse, init_vel_ptr);
    const auto res_fine = run_periodic_sls_wave(part, wave_component, domain_length_m, dt_fine,
                                                n_fine, init_vel_ptr);

    const std::string mode_name = (wave_component == 0) ? "P" : "S";
    const bool improved =
        (res_fine.max_balance_rel_err < res_coarse.max_balance_rel_err) ||
        (res_coarse.max_balance_rel_err < 1.0e-8 && res_fine.max_balance_rel_err < 1.0e-8);
    const bool ok_energy = res_fine.max_balance_rel_err <= kEnergyTol4C && improved &&
                           std::isfinite(res_fine.min_step_dissipation) &&
                           std::isfinite(res_fine.max_step_dissipation) &&
                           std::isfinite(res_coarse.min_step_dissipation) &&
                           res_fine.min_step_dissipation >= -1.0e-18 &&
                           res_coarse.min_step_dissipation >= -1.0e-18 &&
                           res_fine.final_dissipation > 0.0;

    std::cout << std::setprecision(12) << "=== Group 4C Periodic SLS Standing Wave (" << mode_name
              << ") ===\n"
              << "  E0=" << res_fine.initial_energy << " final_K=" << res_fine.final_kinetic
              << " final_U=" << res_fine.final_stored << " final_D=" << res_fine.final_dissipation
              << " D/E0=" << (res_fine.final_dissipation / res_fine.initial_energy) << "\n"
              << "  coarse dt=" << dt_coarse
              << " max_bal_rel_err=" << res_coarse.max_balance_rel_err
              << " min_step_D=" << res_coarse.min_step_dissipation
              << " max_step_D=" << res_coarse.max_step_dissipation << "\n"
              << "  fine   dt=" << dt_fine << " max_bal_rel_err=" << res_fine.max_balance_rel_err
              << " (limit " << kEnergyTol4C << ") min_step_D=" << res_fine.min_step_dissipation
              << " max_step_D=" << res_fine.max_step_dissipation << "\n";

    bool ok_cross = true;
    if (compare_step > 0) {
        const std::string rec_path =
            work_dir + "/output/record_0_" + std::to_string(compare_step) + ".h5";
        const auto prod_disp = read_h5_double_vector(rec_path, "/displacement");
        const auto prod_vel = read_h5_double_vector(rec_path, "/velocity");
        const auto prod_acc = read_h5_double_vector(rec_path, "/acceleration");
        const sem::RestartState prod_rs = sem::read_restart(work_dir + "/output", 0);

        const double err_disp = relative_l2(res_fine.displacement, prod_disp);
        const double err_vel = relative_l2(res_fine.velocity, prod_vel);
        const double err_acc = relative_l2(res_fine.acceleration, prod_acc);
        const double err_rmem = relative_l2(res_fine.rmemory_sls, prod_rs.rmemory_sls);
        const double err_sold = relative_l2(res_fine.strain_old, prod_rs.sls_strain_old);

        ok_cross = (prod_rs.step == compare_step) && (err_disp <= kCrossCheckTol) &&
                   (err_vel <= kCrossCheckTol) && (err_acc <= kCrossCheckTol) &&
                   (err_rmem <= kCrossCheckTol) && (err_sold <= kCrossCheckTol);
        std::cout << "  production cross-check (step=" << compare_step
                  << ", restart_step=" << prod_rs.step << ", tol=" << kCrossCheckTol << "):\n"
                  << "    disp_rel_l2=" << err_disp << " vel_rel_l2=" << err_vel
                  << " acc_rel_l2=" << err_acc << " rmemory_sls_rel_l2=" << err_rmem
                  << " sls_strain_old_rel_l2=" << err_sold << "\n";
    }

    const bool passed = ok_energy && ok_cross;
    std::cout << "  verdict=" << (passed ? "PASS" : "FAIL") << "\n";
    return passed ? 0 : 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string work_dir_4c;
    int wave_component = 0;
    double domain_length_m = 1000.0;
    double dt_coarse = 0.001;
    double dt_fine = 0.0005;
    double duration_s = 0.5;
    int compare_step = -1;
    bool mode_4c = false;
    bool mode_4b = false;

    for (int idx = 1; idx < argc; ++idx) {
        const std::string arg = argv[idx];
        if (arg == "--verify-4c" && idx + 1 < argc) {
            work_dir_4c = argv[++idx];
            mode_4c = true;
        } else if (arg == "--verify-4b") {
            mode_4b = true;
        } else if (arg == "--component" && idx + 1 < argc) {
            wave_component = std::stoi(argv[++idx]);
        } else if (arg == "--length" && idx + 1 < argc) {
            domain_length_m = std::stod(argv[++idx]);
        } else if (arg == "--dt-coarse" && idx + 1 < argc) {
            dt_coarse = std::stod(argv[++idx]);
        } else if (arg == "--dt-fine" && idx + 1 < argc) {
            dt_fine = std::stod(argv[++idx]);
        } else if (arg == "--duration" && idx + 1 < argc) {
            duration_s = std::stod(argv[++idx]);
        } else if (arg == "--compare-step" && idx + 1 < argc) {
            compare_step = std::stoi(argv[++idx]);
        }
    }

    if (mode_4b) {
        const double mu_ref = kDensityRef * kVsRef * kVsRef;
        const double kappa_ref = kDensityRef * (kVpRef * kVpRef - 4.0 * kVsRef * kVsRef / 3.0);
        const auto params =
            build_branch_params(kTauSigma, kTauEpsMu, kTauEpsKappa, mu_ref * kUnrelaxedMuScale,
                                kappa_ref * kUnrelaxedKappaScale);
        const double pure_shear[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        const double pure_bulk[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
        const double mixed[3][3] = {{1.0, 0.4, -0.3}, {0.4, -0.5, 0.2}, {-0.3, 0.2, 0.2}};
        bool all_ok = true;
        std::cout << std::setprecision(12)
                  << "=== Group 4B SLS Material-Point Constitutive & Energy ===\n";
        for (const auto& spec : std::vector<std::pair<std::string, const double (*)[3]>>{
                 {"pure_shear", pure_shear}, {"pure_bulk", pure_bulk}, {"mixed", mixed}}) {
            const auto res = run_material_point_path(spec.first, spec.second, params, kTauSigma,
                                                     kTauEpsMu, kTauEpsKappa);
            const bool ok =
                res.stress_rel_peak_err <= kPeakTol4B && res.branch_rel_peak_err <= kPeakTol4B &&
                std::isfinite(res.min_step_dissipation) &&
                std::isfinite(res.max_step_dissipation) && res.min_step_dissipation >= -1.0e-18 &&
                res.energy_balance_rel_err <= 1.0e-11 && res.total_dissipation > 0.0;
            all_ok = all_ok && ok;
            std::cout << "  " << (ok ? "PASS" : "FAIL") << " path=" << res.name
                      << " stress_peak_err=" << res.stress_rel_peak_err
                      << " (step=" << res.max_stress_step << ")"
                      << " branch_peak_err=" << res.branch_rel_peak_err
                      << " min_dD=" << res.min_step_dissipation
                      << " max_dD=" << res.max_step_dissipation << " W=" << res.total_work
                      << " U_end=" << res.final_stored << " D=" << res.total_dissipation
                      << " bal_err=" << res.energy_balance_rel_err << "\n";
        }
        return all_ok ? 0 : 1;
    }

    if (mode_4c) {
        try {
            return run_cli_4c(work_dir_4c, wave_component, domain_length_m, dt_coarse, dt_fine,
                              duration_s, compare_step);
        } catch (const std::exception& exc) {
            std::cerr << "ERROR: " << exc.what() << "\n";
            return 1;
        }
    }

    return Catch::Session().run(argc, argv);
}

TEST_CASE("SLS material-point branch energy and dissipation match analytical ODE",
          "[sls][energy][4b]") {
    const double mu_ref = kDensityRef * kVsRef * kVsRef;
    const double kappa_ref = kDensityRef * (kVpRef * kVpRef - 4.0 * kVsRef * kVsRef / 3.0);
    const auto params =
        build_branch_params(kTauSigma, kTauEpsMu, kTauEpsKappa, mu_ref * kUnrelaxedMuScale,
                            kappa_ref * kUnrelaxedKappaScale);
    const double pure_shear[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    const double pure_bulk[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    const double mixed[3][3] = {{1.0, 0.4, -0.3}, {0.4, -0.5, 0.2}, {-0.3, 0.2, 0.2}};

#ifdef SEM_DOUBLE_PRECISION
    const double peak_tol = kPeakTol4B;
    const double bal_tol = 1.0e-11;
#else
    const double peak_tol = 1.0e-4;
    const double bal_tol = 1.0e-4;
#endif
    for (const auto& spec : std::vector<std::pair<std::string, const double (*)[3]>>{
             {"pure_shear", pure_shear}, {"pure_bulk", pure_bulk}, {"mixed", mixed}}) {
        const auto res = run_material_point_path(spec.first, spec.second, params, kTauSigma,
                                                 kTauEpsMu, kTauEpsKappa);
        REQUIRE(res.stress_rel_peak_err <= peak_tol);
        REQUIRE(res.branch_rel_peak_err <= peak_tol);
        REQUIRE(std::isfinite(res.min_step_dissipation));
        REQUIRE(std::isfinite(res.max_step_dissipation));
        REQUIRE(res.min_step_dissipation >= -1.0e-16);
        REQUIRE(res.max_step_dissipation > 0.0);
        REQUIRE(res.total_dissipation > 0.0);
        REQUIRE(res.energy_balance_rel_err <= bal_tol);
    }
}
