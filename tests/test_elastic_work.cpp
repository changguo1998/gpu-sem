// tests/test_elastic_work.cpp — Group 4A: Elastic external work & discrete energy balance.
//
// Reads a completed 1-rank FP64 forward run produced by sem_solver_elastic_mpi
// (config.h5, partitions/partition_0.h5, output/wavefield_map_0.h5, output/record_0_{step}.h5)
// and computes:
//   - Half-step velocity:  v_{n+1/2} = (U_{n+1} - U_n) / solver_dt
//   - Half-step energy:    E_{n+1/2} = 0.5 v_{n+1/2}^T M v_{n+1/2} + 0.5 U_n^T K U_{n+1}
//     (K * U_{n+1} evaluated directly via production gather_from_rank, compute_element_residual,
//      scatter_to_rank, exchange_halo on the actual 8^3 mesh)
//   - Step external work:  W_n = 0.5 * F_n^T (u_source(U_{n+1}) - u_source(U_{n-1}))
//     (u_source interpolated independently at source (x,y,z) via 3D Lagrange weights)
//
// Verifies:
//   - /field/cell/damping strictly zero, has_cpml == false, has_attenuation == false
//   - max_m | (E_{m+1/2} - E_{1/2}) - sum_{n=1}^m W_n | / sum_{n} |W_n| <= 1e-8
//   - Reports post-cutoff energy drift separately.
//
// Usage:
//   test_elastic_work --run-dir <dir> --cutoff-step <step>

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "sem/assembly.hpp"
#include "sem/element.hpp"
#include "sem/exchange.hpp"
#include "sem/gll.hpp"
#include "sem/io.hpp"
#include "sem/types.hpp"

namespace {

constexpr double kEnergyWorkTol = 1.0e-8;

std::vector<double> lagrange_basis_1d(double xi_eval, const std::vector<sem::Real>& nodes) {
    const int ngll = static_cast<int>(nodes.size());
    std::vector<double> weights(ngll, 1.0);
    for (int i = 0; i < ngll; ++i) {
        for (int j = 0; j < ngll; ++j) {
            if (i != j) {
                weights[i] *= (xi_eval - static_cast<double>(nodes[j])) /
                              (static_cast<double>(nodes[i]) - static_cast<double>(nodes[j]));
            }
        }
    }
    return weights;
}

// Independently locate a physical point inside a single axis-aligned rectilinear element
// and return element index plus 3D Lagrange interpolation weights.
void locate_point_independent(const sem::RankData& part,
                              const std::vector<sem::Real>& gll_nodes_1d, double target_x,
                              double target_y, double target_z, int& cell_out,
                              std::vector<double>& weights_out) {
    const int ngll = part.ngll;
    const int n_node = ngll * ngll * ngll;
    for (int cell = 0; cell < part.n_local_cell; ++cell) {
        const size_t base = static_cast<size_t>(cell) * n_node;
        double xmin = part.coords[base * 3 + 0];
        double xmax = xmin;
        double ymin = part.coords[base * 3 + 1];
        double ymax = ymin;
        double zmin = part.coords[base * 3 + 2];
        double zmax = zmin;
        for (int idx = 1; idx < n_node; ++idx) {
            xmin = std::min(xmin, static_cast<double>(part.coords[(base + idx) * 3 + 0]));
            xmax = std::max(xmax, static_cast<double>(part.coords[(base + idx) * 3 + 0]));
            ymin = std::min(ymin, static_cast<double>(part.coords[(base + idx) * 3 + 1]));
            ymax = std::max(ymax, static_cast<double>(part.coords[(base + idx) * 3 + 1]));
            zmin = std::min(zmin, static_cast<double>(part.coords[(base + idx) * 3 + 2]));
            zmax = std::max(zmax, static_cast<double>(part.coords[(base + idx) * 3 + 2]));
        }
        const double margin = 1.0e-9;
        if (target_x >= xmin - margin && target_x <= xmax + margin && target_y >= ymin - margin &&
            target_y <= ymax + margin && target_z >= zmin - margin && target_z <= zmax + margin) {
            const double xi = 2.0 * (target_x - xmin) / (xmax - xmin) - 1.0;
            const double eta = 2.0 * (target_y - ymin) / (ymax - ymin) - 1.0;
            const double zeta = 2.0 * (target_z - zmin) / (zmax - zmin) - 1.0;
            const auto wx = lagrange_basis_1d(xi, gll_nodes_1d);
            const auto wy = lagrange_basis_1d(eta, gll_nodes_1d);
            const auto wz = lagrange_basis_1d(zeta, gll_nodes_1d);
            weights_out.assign(n_node, 0.0);
            for (int i = 0; i < ngll; ++i) {
                for (int j = 0; j < ngll; ++j) {
                    for (int k = 0; k < ngll; ++k) {
                        weights_out[(i * ngll + j) * ngll + k] = wx[i] * wy[j] * wz[k];
                    }
                }
            }
            cell_out = cell;
            return;
        }
    }
    throw std::runtime_error("Independent source locator did not find containing element");
}

std::vector<double> read_displacement_step(const std::string& path) {
    hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("Cannot open record file: " + path);
    }
    hid_t dset = H5Dopen2(file_id, "/displacement", H5P_DEFAULT);
    if (dset < 0) {
        H5Fclose(file_id);
        throw std::runtime_error("Missing /displacement in: " + path);
    }
    hid_t space = H5Dget_space(dset);
    const hsize_t count = static_cast<hsize_t>(H5Sget_simple_extent_npoints(space));
    std::vector<double> data(count);
    const herr_t status =
        H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
    H5Sclose(space);
    H5Dclose(dset);
    H5Fclose(file_id);
    if (status < 0) {
        throw std::runtime_error("Failed reading /displacement from: " + path);
    }
    return data;
}

std::vector<int32_t> read_output_node_rank(const std::string& map_path) {
    hid_t file_id = H5Fopen(map_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("Cannot open wavefield map: " + map_path);
    }
    auto node_rank = sem::read_dataset_int32(file_id, "/output_node_rank");
    H5Fclose(file_id);
    return node_rank;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string run_dir;
    int cutoff_step = -1;
    for (int idx = 1; idx < argc; ++idx) {
        const std::string arg = argv[idx];
        if (arg == "--run-dir" && idx + 1 < argc) {
            run_dir = argv[++idx];
        } else if (arg == "--cutoff-step" && idx + 1 < argc) {
            cutoff_step = std::stoi(argv[++idx]);
        }
    }
    if (run_dir.empty()) {
        std::cerr << "Usage: test_elastic_work --run-dir <dir> --cutoff-step <step>\n";
        return 2;
    }

    const sem::ConfigData cfg = sem::read_config(run_dir + "/config.h5");
    const sem::RankData part = sem::read_partition(run_dir + "/partitions/partition_0.h5", 0);

    if (part.has_cpml || part.has_attenuation) {
        std::cerr << "FAIL: Group 4A requires no C-PML and no attenuation\n";
        return 1;
    }
    for (sem::Real damp_val : part.pml_damping) {
        if (damp_val != 0.0) {
            std::cerr << "FAIL: Non-zero legacy damping detected\n";
            return 1;
        }
    }
    if (cfg.stf_values.empty() || cfg.stf_values[0] != 0.0) {
        std::cerr << "FAIL: First-step load stf_values[0] must be strictly zero\n";
        return 1;
    }

    const int ngll = part.ngll;
    const int n_node = ngll * ngll * ngll;
    const int n_rank_node = part.n_rank_node;
    const int n_rank_dof = n_rank_node * 3;
    const auto gll_nodes_1d = sem::gll_nodes(ngll - 1);
    const auto gll_weights_1d = sem::gll_weights(ngll - 1, gll_nodes_1d);
    const auto derivative_matrix = sem::gll_derivative_matrix(ngll - 1, gll_nodes_1d);

    // Verify output_node_rank maps cleanly to rank_node.
    const auto output_node_rank = read_output_node_rank(run_dir + "/output/wavefield_map_0.h5");
    if (static_cast<int>(output_node_rank.size()) != n_rank_node) {
        std::cerr << "FAIL: wavefield output node count mismatch\n";
        return 1;
    }

    // Assemble deduplicated global nodal mass.
    std::vector<double> rank_node_mass(n_rank_node, 0.0);
    for (int cell = 0; cell < part.n_local_cell; ++cell) {
        for (int idx = 0; idx < n_node; ++idx) {
            const int node_id = part.local_cell2rank_node[cell * n_node + idx];
            rank_node_mass[node_id] += static_cast<double>(part.mass[cell * n_node + idx]);
        }
    }

    // Independently locate source point and compute interpolation weights.
    int source_cell = -1;
    std::vector<double> source_weights;
    locate_point_independent(part, gll_nodes_1d, cfg.source_x, cfg.source_y, cfg.source_z,
                             source_cell, source_weights);
    auto interp_source_disp = [&](const std::vector<double>& disp_vec) {
        double val[3] = {0.0, 0.0, 0.0};
        const size_t base = static_cast<size_t>(source_cell) * n_node;
        for (int idx = 0; idx < n_node; ++idx) {
            const int rank_node = part.local_cell2rank_node[base + idx];
            const double wval = source_weights[idx];
            val[0] += wval * disp_vec[rank_node * 3 + 0];
            val[1] += wval * disp_vec[rank_node * 3 + 1];
            val[2] += wval * disp_vec[rank_node * 3 + 2];
        }
        return std::array<double, 3>{val[0], val[1], val[2]};
    };

    auto unpack_to_rank = [&](const std::vector<double>& packed) {
        std::vector<double> out(n_rank_dof, 0.0);
        for (size_t idx = 0; idx < output_node_rank.size(); ++idx) {
            const int rank_node = output_node_rank[idx];
            out[rank_node * 3 + 0] = packed[idx * 3 + 0];
            out[rank_node * 3 + 1] = packed[idx * 3 + 1];
            out[rank_node * 3 + 2] = packed[idx * 3 + 2];
        }
        return out;
    };

    std::vector<sem::Real> local_cell_disp(static_cast<size_t>(part.n_local_cell) * n_node * 3,
                                           0.0);
    std::vector<sem::Real> local_cell_residual(static_cast<size_t>(part.n_local_cell) * n_node * 3,
                                               0.0);
    std::vector<sem::Real> rank_residual(n_rank_dof, 0.0);
    auto apply_stiffness = [&](const std::vector<double>& disp_in,
                               std::vector<sem::Real>& stiff_out) {
        std::vector<sem::Real> disp_real(disp_in.begin(), disp_in.end());
        sem::gather_from_rank(disp_real, part.local_cell2rank_node, part.n_local_cell, n_node,
                              local_cell_disp);
        std::fill(local_cell_residual.begin(), local_cell_residual.end(), 0.0);
        sem::compute_element_residual(part.n_local_cell, part.dxi_dx.data(), part.jacobian.data(),
                                      part.lambda_.data(), part.mu_.data(),
                                      derivative_matrix.data(), gll_weights_1d.data(), ngll,
                                      local_cell_disp.data(), local_cell_residual.data());
        std::fill(rank_residual.begin(), rank_residual.end(), 0.0);
        sem::scatter_to_rank(local_cell_residual, part.local_cell2rank_node, part.n_local_cell,
                             n_node, rank_residual);
        sem::exchange_halo(part.exchange_patterns, rank_residual, 3);
        stiff_out.resize(n_rank_dof);
        for (int dof = 0; dof < n_rank_dof; ++dof) {
            stiff_out[dof] = -rank_residual[dof];
        }
    };

    const int nsteps = cfg.nsteps;
    const double solver_dt = cfg.solver_dt;
    if (nsteps < 4) {
        std::cerr << "FAIL: Need at least 4 steps\n";
        return 1;
    }

    if (cutoff_step >= 0 && (cutoff_step == 0 || cutoff_step >= nsteps - 2)) {
        std::cerr << "FAIL: --cutoff-step must be strictly inside [1, " << (nsteps - 3) << "]\n";
        return 1;
    }

    // Load U_0, U_1, U_2 sliding window (record_0_{n}.h5 stores U_n).
    std::vector<double> disp_prev =
        unpack_to_rank(read_displacement_step(run_dir + "/output/record_0_0.h5"));
    std::vector<double> disp_curr =
        unpack_to_rank(read_displacement_step(run_dir + "/output/record_0_1.h5"));
    std::vector<sem::Real> stiff_next;

    auto compute_half_energy = [&](const std::vector<double>& left_disp,
                                   const std::vector<double>& right_disp) {
        double kinetic = 0.0;
        const double inv_dt = 1.0 / solver_dt;
        for (int node_id = 0; node_id < n_rank_node; ++node_id) {
            const double mass_val = rank_node_mass[node_id];
            for (int comp = 0; comp < 3; ++comp) {
                const int dof = node_id * 3 + comp;
                const double vel_half = (right_disp[dof] - left_disp[dof]) * inv_dt;
                kinetic += 0.5 * mass_val * vel_half * vel_half;
            }
        }
        apply_stiffness(right_disp, stiff_next);
        double potential = 0.0;
        for (int dof = 0; dof < n_rank_dof; ++dof) {
            potential += 0.5 * left_disp[dof] * stiff_next[dof];
        }
        return std::array<double, 3>{kinetic + potential, kinetic, potential};
    };

    const auto energy_init = compute_half_energy(disp_prev, disp_curr);
    double cumulative_work = 0.0;
    double cumulative_abs_work = 0.0;
    double max_balance_abs_err = 0.0;
    int max_balance_step = -1;
    double energy_at_cutoff = 0.0;
    bool captured_cutoff = false;
    double min_post_cutoff_energy = std::numeric_limits<double>::infinity();
    double max_post_cutoff_energy = -std::numeric_limits<double>::infinity();
    double max_post_cutoff_abs_drift = 0.0;
    int max_post_cutoff_step = -1;
    double max_total_energy = energy_init[0];
    double min_total_energy = energy_init[0];
    double final_energy = energy_init[0];
    double final_balance_err = 0.0;

    std::vector<double> step_energies;
    step_energies.reserve(nsteps);

    // Step loop: at index step = n (1 <= n <= nsteps - 2), advance from (U_{n-1}, U_n) to U_{n+1}.
    //   E_{n+1/2} - E_{n-1/2} = W_n = 0.5 * F_n^T * (u_source(U_{n+1}) - u_source(U_{n-1}))
    std::vector<double> balance_abs_history;
    balance_abs_history.reserve(nsteps);
    for (int step = 1; step < nsteps - 1; ++step) {
        std::vector<double> disp_next = unpack_to_rank(read_displacement_step(
            run_dir + "/output/record_0_" + std::to_string(step + 1) + ".h5"));
        const auto energy_next = compute_half_energy(disp_curr, disp_next);
        const auto u_src_prev = interp_source_disp(disp_prev);
        const auto u_src_next = interp_source_disp(disp_next);
        const double stf_val =
            (step < static_cast<int>(cfg.stf_values.size())) ? cfg.stf_values[step] : 0.0;
        const double work_step = 0.5 * stf_val *
                                 (cfg.source_force_vector[0] * (u_src_next[0] - u_src_prev[0]) +
                                  cfg.source_force_vector[1] * (u_src_next[1] - u_src_prev[1]) +
                                  cfg.source_force_vector[2] * (u_src_next[2] - u_src_prev[2]));
        cumulative_work += work_step;
        cumulative_abs_work += std::abs(work_step);

        const double balance_abs_err =
            std::abs((energy_next[0] - energy_init[0]) - cumulative_work);
        if (balance_abs_err > max_balance_abs_err) {
            max_balance_abs_err = balance_abs_err;
            max_balance_step = step;
        }
        max_total_energy = std::max(max_total_energy, energy_next[0]);
        min_total_energy = std::min(min_total_energy, energy_next[0]);
        final_energy = energy_next[0];
        final_balance_err = balance_abs_err;

        if (cutoff_step > 0 && step == cutoff_step) {
            energy_at_cutoff = energy_next[0];
            captured_cutoff = true;
        } else if (cutoff_step > 0 && step > cutoff_step) {
            min_post_cutoff_energy = std::min(min_post_cutoff_energy, energy_next[0]);
            max_post_cutoff_energy = std::max(max_post_cutoff_energy, energy_next[0]);
            const double drift = std::abs(energy_next[0] - energy_at_cutoff);
            if (drift > max_post_cutoff_abs_drift) {
                max_post_cutoff_abs_drift = drift;
                max_post_cutoff_step = step;
            }
        }

        disp_prev = std::move(disp_curr);
        disp_curr = std::move(disp_next);
    }

    const double rel_balance_err = max_balance_abs_err / cumulative_abs_work;
    const bool cutoff_ok =
        (cutoff_step <= 0) ||
        (captured_cutoff && std::isfinite(energy_at_cutoff) && energy_at_cutoff > 0.0 &&
         std::isfinite(min_post_cutoff_energy) && std::isfinite(max_post_cutoff_energy));
    const double rel_post_cutoff_drift = (cutoff_step > 0 && cutoff_ok)
                                             ? (max_post_cutoff_abs_drift / energy_at_cutoff)
                                             : std::numeric_limits<double>::quiet_NaN();
    const bool valid_signal = std::isfinite(cumulative_abs_work) && cumulative_abs_work > 0.0 &&
                              std::isfinite(energy_init[0]) && std::isfinite(min_total_energy) &&
                              std::isfinite(max_total_energy) && max_total_energy > 0.0 &&
                              std::isfinite(final_energy) && std::isfinite(rel_balance_err) &&
                              cutoff_ok &&
                              ((cutoff_step <= 0) || std::isfinite(rel_post_cutoff_drift));
    const bool passed = valid_signal && rel_balance_err <= kEnergyWorkTol &&
                        ((cutoff_step <= 0) || rel_post_cutoff_drift <= kEnergyWorkTol);

    std::cout << std::setprecision(12) << "=== Group 4A Elastic External Work Balance ===\n"
              << "  n_cells=" << part.n_local_cell << " n_rank_node=" << n_rank_node
              << " solver_dt=" << solver_dt << " nsteps=" << nsteps
              << " cutoff_step=" << cutoff_step << "\n"
              << "  source_cell_independent=" << source_cell << "\n"
              << "  E_init=" << energy_init[0] << " E_final=" << final_energy
              << " E_min=" << min_total_energy << " E_max=" << max_total_energy
              << " E_cutoff=" << energy_at_cutoff << "\n"
              << "  cumulative_work=" << cumulative_work
              << " cumulative_abs_work=" << cumulative_abs_work << "\n"
              << "  max_balance_abs_err=" << max_balance_abs_err << " at step=" << max_balance_step
              << " rel_balance_err=" << rel_balance_err << " (limit " << kEnergyWorkTol << ")\n"
              << "  final_balance_rel_err=" << (final_balance_err / cumulative_abs_work) << "\n"
              << "  post_cutoff_E_min=" << min_post_cutoff_energy
              << " post_cutoff_E_max=" << max_post_cutoff_energy << "\n"
              << "  post_cutoff_max_abs_drift=" << max_post_cutoff_abs_drift
              << " at step=" << max_post_cutoff_step
              << " rel_post_cutoff_drift=" << rel_post_cutoff_drift << " (limit " << kEnergyWorkTol
              << ")\n"
              << "  verdict=" << (passed ? "PASS" : "FAIL") << "\n";

    return passed ? 0 : 1;
}
