// tests/test_global_stiffness.cpp — Group 1: Global elastic stiffness operator verification.
//
// Verifies CG-SEM global stiffness operator K (defined as K * vector = -residual after
// element-residual computation, scatter_to_rank, and MPI exchange_halo) on a 2x2x2
// regular hexahedral mesh ([0, 200]^3 m, order 4, NGLL=5, 9^3=729 unique nodes, 2187 DOFs)
// with all six faces free and zero legacy damping:
//   1. Bilinear symmetry: |x^T K y - y^T K x| / (||x|| ||Ky|| + ||y|| ||Kx||) <= 1e-11
//   2. Positive semi-definiteness: x^T K x >= -1e-11 ||x|| ||Kx||
//   3. Linear displacement field energy vs independent analytical GLL strain energy (<= 1e-10)
//   4. Full 2187x2187 matrix assembly, symmetry, Eigen spectrum (exactly 6 zero modes)
//   5. 1-rank vs 2-rank full matrix consistency aligned by global node ID (<= 1e-11)
//
// CLI modes (in addition to Catch2 tests):
//   mpirun -np <1|2> test_global_stiffness --verify-dir <partitions_dir> [--save-matrix <path>]
//                                          [--compare-matrix <path>]

#define CATCH_CONFIG_RUNNER
#include <hdf5.h>
#include <mpi.h>

#include <Eigen/Dense>
#include <algorithm>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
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

constexpr int kExpectedGlobalNodes = 729;
constexpr int kExpectedGlobalDofs = kExpectedGlobalNodes * 3;
constexpr double kSymmetryTol = 1.0e-11;
constexpr double kEnergyTol = 1.0e-10;
constexpr double kMatrixTol = 1.0e-11;
constexpr double kZeroEigenTolFactor = 1.0e-10;
constexpr uint64_t kRandomSeed = 20261225ULL;

struct GlobalStiffnessContext {
    sem::RankData part;
    int rank = 0;
    int nprocs = 1;
    int ngll = 0;
    int n_node_per_cell = 0;
    int n_global_node = 0;
    int n_global_dof = 0;
    std::vector<sem::Real> gll_coords_1d;
    std::vector<sem::Real> gll_weight_1d;
    std::vector<sem::Real> derivative_matrix;
    std::vector<int32_t> rank_node_to_global;
    std::vector<int32_t> node_share_count;
    std::vector<sem::Real> global_coords;  // [n_global_node * 3]
    std::vector<sem::Real> global_lambda;
    std::vector<sem::Real> global_mu;

    // Reusable work buffers
    std::vector<sem::Real> rank_displacement;
    std::vector<sem::Real> rank_residual;
    std::vector<sem::Real> local_cell_displacement;
    std::vector<sem::Real> local_cell_residual;

    void init(const sem::RankData& input_part, int mpi_rank, int mpi_size) {
        part = input_part;
        rank = mpi_rank;
        nprocs = mpi_size;
        ngll = part.ngll;
        n_node_per_cell = ngll * ngll * ngll;

        const int polynomial_order = ngll - 1;
        gll_coords_1d = sem::gll_nodes(polynomial_order);
        gll_weight_1d = sem::gll_weights(polynomial_order, gll_coords_1d);
        derivative_matrix = sem::gll_derivative_matrix(polynomial_order, gll_coords_1d);

        if (part.local_cell2rank_node.empty() || part.local_cell2global_node.empty()) {
            throw std::runtime_error("Partition missing local_cell2rank_node/global_node");
        }

        rank_node_to_global.assign(part.n_rank_node, -1);
        int local_max_global_id = -1;
        const size_t total_local_nodes = static_cast<size_t>(part.n_local_cell) * n_node_per_cell;
        for (size_t idx = 0; idx < total_local_nodes; ++idx) {
            const int32_t rank_node = part.local_cell2rank_node[idx];
            const int32_t global_node = part.local_cell2global_node[idx];
            if (rank_node_to_global[rank_node] < 0) {
                rank_node_to_global[rank_node] = global_node;
            } else if (rank_node_to_global[rank_node] != global_node) {
                throw std::runtime_error("Inconsistent rank_node -> global_node mapping");
            }
            local_max_global_id = std::max(local_max_global_id, global_node);
        }

        int max_global_id = local_max_global_id;
        MPI_Allreduce(&local_max_global_id, &max_global_id, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        n_global_node = max_global_id + 1;
        n_global_dof = n_global_node * 3;

        node_share_count.assign(part.n_rank_node, 1);
        for (const auto& pattern : part.exchange_patterns) {
            std::set<int> shared_nodes;
            for (int dof_idx : pattern.recv_dof_indices) {
                shared_nodes.insert(dof_idx / 3);
            }
            for (int node_id : shared_nodes) {
                node_share_count[node_id] += 1;
            }
        }

        // Gather deduplicated global coordinates and material constants (verify consistency).
        std::vector<double> local_coords(static_cast<size_t>(n_global_node) * 3, 0.0);
        std::vector<double> local_lambda(n_global_node, 0.0);
        std::vector<double> local_mu(n_global_node, 0.0);
        std::vector<int> local_seen(n_global_node, 0);
        for (size_t idx = 0; idx < total_local_nodes; ++idx) {
            const int32_t global_node = part.local_cell2global_node[idx];
            if (!local_seen[global_node]) {
                local_seen[global_node] = 1;
                local_coords[global_node * 3 + 0] = part.coords[idx * 3 + 0];
                local_coords[global_node * 3 + 1] = part.coords[idx * 3 + 1];
                local_coords[global_node * 3 + 2] = part.coords[idx * 3 + 2];
                local_lambda[global_node] = part.lambda_[idx];
                local_mu[global_node] = part.mu_[idx];
            }
        }
        std::vector<int> global_seen(n_global_node, 0);
        MPI_Allreduce(local_seen.data(), global_seen.data(), n_global_node, MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);
        std::vector<double> sum_coords(static_cast<size_t>(n_global_node) * 3, 0.0);
        std::vector<double> sum_lambda(n_global_node, 0.0);
        std::vector<double> sum_mu(n_global_node, 0.0);
        MPI_Allreduce(local_coords.data(), sum_coords.data(), n_global_node * 3, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(local_lambda.data(), sum_lambda.data(), n_global_node, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
        MPI_Allreduce(local_mu.data(), sum_mu.data(), n_global_node, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);

        global_coords.resize(static_cast<size_t>(n_global_node) * 3);
        global_lambda.resize(n_global_node);
        global_mu.resize(n_global_node);
        for (int node_id = 0; node_id < n_global_node; ++node_id) {
            if (global_seen[node_id] <= 0) {
                throw std::runtime_error("Missing global node in partition assembly");
            }
            const double inv_count = 1.0 / static_cast<double>(global_seen[node_id]);
            global_coords[node_id * 3 + 0] = sum_coords[node_id * 3 + 0] * inv_count;
            global_coords[node_id * 3 + 1] = sum_coords[node_id * 3 + 1] * inv_count;
            global_coords[node_id * 3 + 2] = sum_coords[node_id * 3 + 2] * inv_count;
            global_lambda[node_id] = sum_lambda[node_id] * inv_count;
            global_mu[node_id] = sum_mu[node_id] * inv_count;
        }

        rank_displacement.assign(static_cast<size_t>(part.n_rank_node) * 3, 0.0);
        rank_residual.assign(static_cast<size_t>(part.n_rank_node) * 3, 0.0);
        local_cell_displacement.assign(total_local_nodes * 3, 0.0);
        local_cell_residual.assign(total_local_nodes * 3, 0.0);
    }

    // Apply global stiffness operator K to a global DOF vector and return K * input_global.
    // Calls production gather_from_rank, sem_elastic::compute_element_residual,
    // scatter_to_rank, and exchange_halo directly. Negates residual because scatter_residual
    // accumulates -(stress : grad N * J * w).
    void apply_stiffness(const std::vector<double>& input_global,
                         std::vector<double>& output_global,
                         double* shared_consistency_err = nullptr) {
        std::fill(rank_displacement.begin(), rank_displacement.end(), 0.0);
        for (int rank_node = 0; rank_node < part.n_rank_node; ++rank_node) {
            const int32_t global_node = rank_node_to_global[rank_node];
            if (global_node < 0)
                continue;
            rank_displacement[rank_node * 3 + 0] = input_global[global_node * 3 + 0];
            rank_displacement[rank_node * 3 + 1] = input_global[global_node * 3 + 1];
            rank_displacement[rank_node * 3 + 2] = input_global[global_node * 3 + 2];
        }

        sem::gather_from_rank(rank_displacement, part.local_cell2rank_node, part.n_local_cell,
                              n_node_per_cell, local_cell_displacement);

        std::fill(local_cell_residual.begin(), local_cell_residual.end(), 0.0);
        sem::compute_element_residual(part.n_local_cell, part.dxi_dx.data(), part.jacobian.data(),
                                      part.lambda_.data(), part.mu_.data(),
                                      derivative_matrix.data(), gll_weight_1d.data(), ngll,
                                      local_cell_displacement.data(), local_cell_residual.data());

        std::fill(rank_residual.begin(), rank_residual.end(), 0.0);
        sem::scatter_to_rank(local_cell_residual, part.local_cell2rank_node, part.n_local_cell,
                             n_node_per_cell, rank_residual);

        sem::exchange_halo(part.exchange_patterns, rank_residual, 3);

        // Deduplicated global assembly: weight each rank's copy by 1/share_count and sum.
        std::vector<double> weighted_local(n_global_dof, 0.0);
        for (int rank_node = 0; rank_node < part.n_rank_node; ++rank_node) {
            const int32_t global_node = rank_node_to_global[rank_node];
            if (global_node < 0)
                continue;
            const double inv_share = 1.0 / static_cast<double>(node_share_count[rank_node]);
            for (int comp = 0; comp < 3; ++comp) {
                const double stiffness_val =
                    -static_cast<double>(rank_residual[rank_node * 3 + comp]);
                weighted_local[global_node * 3 + comp] += stiffness_val * inv_share;
            }
        }
        output_global.assign(n_global_dof, 0.0);
        MPI_Allreduce(weighted_local.data(), output_global.data(), n_global_dof, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);

        if (shared_consistency_err != nullptr) {
            double local_max_diff = 0.0;
            for (int rank_node = 0; rank_node < part.n_rank_node; ++rank_node) {
                if (node_share_count[rank_node] <= 1)
                    continue;
                const int32_t global_node = rank_node_to_global[rank_node];
                for (int comp = 0; comp < 3; ++comp) {
                    const double stiffness_val =
                        -static_cast<double>(rank_residual[rank_node * 3 + comp]);
                    const double diff =
                        std::abs(stiffness_val - output_global[global_node * 3 + comp]);
                    local_max_diff = std::max(local_max_diff, diff);
                }
            }
            MPI_Allreduce(&local_max_diff, shared_consistency_err, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD);
        }
    }

    double count_shared_global_nodes() const {
        int local_shared = 0;
        std::vector<int> global_flag(n_global_node, 0);
        for (int rank_node = 0; rank_node < part.n_rank_node; ++rank_node) {
            if (node_share_count[rank_node] > 1) {
                const int32_t global_node = rank_node_to_global[rank_node];
                if (global_node >= 0) {
                    global_flag[global_node] = 1;
                }
            }
        }
        std::vector<int> any_shared(n_global_node, 0);
        MPI_Allreduce(global_flag.data(), any_shared.data(), n_global_node, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        for (int flag : any_shared) {
            local_shared += flag;
        }
        return static_cast<double>(local_shared);
    }
};

double dot_product(const std::vector<double>& left, const std::vector<double>& right) {
    double total = 0.0;
    for (size_t idx = 0; idx < left.size(); ++idx) {
        total += left[idx] * right[idx];
    }
    return total;
}

double vector_norm(const std::vector<double>& vec) {
    return std::sqrt(dot_product(vec, vec));
}

// Independently build a clean 2x2x2 [0, 200]^3 m hexahedral partition in memory
// (used for standalone Catch2 execution without external HDF5 files).
sem::RankData build_inmemory_2x2x2_partition(int rank, int nprocs, int polynomial_order) {
    const int ngll = polynomial_order + 1;
    const int n_node_per_cell = ngll * ngll * ngll;
    const auto gll_pts = sem::gll_nodes(polynomial_order);
    const auto gll_wts = sem::gll_weights(polynomial_order, gll_pts);
    const double cell_size = 100.0;
    const double half_size = 0.5 * cell_size;
    const double density_val = 2500.0;
    const double vp_val = 4000.0;
    const double vs_val = 2300.0;
    const double mu_val = density_val * vs_val * vs_val;
    const double lambda_val = density_val * (vp_val * vp_val - 2.0 * vs_val * vs_val);

    const int nx_nodes = 2 * polynomial_order + 1;
    const int ny_nodes = 2 * polynomial_order + 1;
    const int nz_nodes = 2 * polynomial_order + 1;

    auto global_id_of = [&](int gx, int gy, int gz) -> int32_t {
        return static_cast<int32_t>((gz * ny_nodes + gy) * nx_nodes + gx);
    };

    sem::RankData part;
    part.ngll = ngll;
    part.has_cpml = false;
    part.has_attenuation = false;

    std::vector<int> owned_cells;
    for (int cell_z = 0; cell_z < 2; ++cell_z) {
        for (int cell_y = 0; cell_y < 2; ++cell_y) {
            for (int cell_x = 0; cell_x < 2; ++cell_x) {
                const int global_cell = (cell_z * 2 + cell_y) * 2 + cell_x;
                const int owner = (nprocs == 2) ? cell_x : 0;
                if (owner == rank) {
                    owned_cells.push_back(global_cell);
                }
            }
        }
    }

    part.n_local_cell = static_cast<int>(owned_cells.size());
    part.n_total_cell = part.n_local_cell;
    const size_t total_nodes = static_cast<size_t>(part.n_local_cell) * n_node_per_cell;
    part.coords.resize(total_nodes * 3);
    part.jacobian.resize(total_nodes);
    part.dxi_dx.assign(total_nodes * 9, 0.0);
    part.mass.resize(total_nodes);
    part.vp.assign(total_nodes, vp_val);
    part.vs.assign(total_nodes, vs_val);
    part.density.assign(total_nodes, density_val);
    part.lambda_.assign(total_nodes, lambda_val);
    part.mu_.assign(total_nodes, mu_val);
    part.pml_damping.assign(total_nodes, 0.0);
    part.is_pml.assign(part.n_local_cell, 0);
    part.local_cell2global_node.resize(total_nodes);

    std::set<int32_t> unique_global_nodes;
    for (int local_cell = 0; local_cell < part.n_local_cell; ++local_cell) {
        const int global_cell = owned_cells[local_cell];
        part.local_cell_ids.push_back(global_cell);
        const int cell_x = global_cell % 2;
        const int cell_y = (global_cell / 2) % 2;
        const int cell_z = global_cell / 4;
        for (int i = 0; i < ngll; ++i) {
            for (int j = 0; j < ngll; ++j) {
                for (int k = 0; k < ngll; ++k) {
                    const size_t flat_idx = static_cast<size_t>(local_cell) * n_node_per_cell +
                                            static_cast<size_t>((i * ngll + j) * ngll + k);
                    const double coord_x =
                        (cell_x + 0.5 * (static_cast<double>(gll_pts[i]) + 1.0)) * cell_size;
                    const double coord_y =
                        (cell_y + 0.5 * (static_cast<double>(gll_pts[j]) + 1.0)) * cell_size;
                    const double coord_z =
                        (cell_z + 0.5 * (static_cast<double>(gll_pts[k]) + 1.0)) * cell_size;
                    part.coords[flat_idx * 3 + 0] = coord_x;
                    part.coords[flat_idx * 3 + 1] = coord_y;
                    part.coords[flat_idx * 3 + 2] = coord_z;
                    part.jacobian[flat_idx] = half_size * half_size * half_size;
                    part.dxi_dx[flat_idx * 9 + 0] = 1.0 / half_size;
                    part.dxi_dx[flat_idx * 9 + 4] = 1.0 / half_size;
                    part.dxi_dx[flat_idx * 9 + 8] = 1.0 / half_size;
                    part.mass[flat_idx] =
                        density_val * part.jacobian[flat_idx] * static_cast<double>(gll_wts[i]) *
                        static_cast<double>(gll_wts[j]) * static_cast<double>(gll_wts[k]);
                    const int32_t global_node =
                        global_id_of(cell_x * polynomial_order + i, cell_y * polynomial_order + j,
                                     cell_z * polynomial_order + k);
                    part.local_cell2global_node[flat_idx] = global_node;
                    unique_global_nodes.insert(global_node);
                }
            }
        }
    }

    std::vector<int32_t> sorted_globals(unique_global_nodes.begin(), unique_global_nodes.end());
    part.n_rank_node = static_cast<int>(sorted_globals.size());
    std::vector<int32_t> global_to_rank(static_cast<size_t>(nx_nodes * ny_nodes * nz_nodes), -1);
    for (int rank_node = 0; rank_node < part.n_rank_node; ++rank_node) {
        global_to_rank[sorted_globals[rank_node]] = rank_node;
    }
    part.local_cell2rank_node.resize(total_nodes);
    for (size_t idx = 0; idx < total_nodes; ++idx) {
        part.local_cell2rank_node[idx] = global_to_rank[part.local_cell2global_node[idx]];
    }

    if (nprocs == 2) {
        sem::RankData::ExchangePattern pattern;
        pattern.neighbor_rank = 1 - rank;
        const int shared_gx = polynomial_order;
        for (int gz = 0; gz < nz_nodes; ++gz) {
            for (int gy = 0; gy < ny_nodes; ++gy) {
                const int32_t global_node = global_id_of(shared_gx, gy, gz);
                const int32_t rank_node = global_to_rank[global_node];
                for (int comp = 0; comp < 3; ++comp) {
                    const int dof = rank_node * 3 + comp;
                    pattern.send_dof_indices.push_back(dof);
                    pattern.recv_dof_indices.push_back(dof);
                }
            }
        }
        part.exchange_patterns.push_back(std::move(pattern));
    }

    return part;
}

bool save_matrix_binary(const std::string& path, const Eigen::MatrixXd& matrix) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream)
        return false;
    const int64_t rows = matrix.rows();
    const int64_t cols = matrix.cols();
    stream.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    stream.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    stream.write(reinterpret_cast<const char*>(matrix.data()),
                 static_cast<std::streamsize>(rows * cols * sizeof(double)));
    return static_cast<bool>(stream);
}

bool load_matrix_binary(const std::string& path, Eigen::MatrixXd& matrix) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        return false;
    int64_t rows = 0;
    int64_t cols = 0;
    stream.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    stream.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    if (rows <= 0 || cols <= 0)
        return false;
    matrix.resize(rows, cols);
    stream.read(reinterpret_cast<char*>(matrix.data()),
                static_cast<std::streamsize>(rows * cols * sizeof(double)));
    return static_cast<bool>(stream);
}

int run_group1_verification(const sem::RankData& input_part, int rank, int nprocs,
                            const std::string& save_matrix_path,
                            const std::string& compare_matrix_path) {
    int failures = 0;
    // Verify legacy damping is strictly zero everywhere and no C-PML / attenuation.
    double local_max_damping = 0.0;
    for (sem::Real damp_val : input_part.pml_damping) {
        local_max_damping = std::max(local_max_damping, std::abs(static_cast<double>(damp_val)));
    }
    double global_max_damping = 0.0;
    MPI_Allreduce(&local_max_damping, &global_max_damping, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    int local_has_cpml = input_part.has_cpml ? 1 : 0;
    int global_has_cpml = 0;
    MPI_Allreduce(&local_has_cpml, &global_has_cpml, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    int local_has_att = input_part.has_attenuation ? 1 : 0;
    int global_has_att = 0;
    MPI_Allreduce(&local_has_att, &global_has_att, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << std::setprecision(12);
        std::cout << "=== Group 1 Global Elastic Stiffness Operator (nprocs=" << nprocs
                  << ") ===\n";
        std::cout << "  has_cpml=" << global_has_cpml << " has_attenuation=" << global_has_att
                  << " max_abs_damping=" << global_max_damping << "\n";
    }
    if (global_has_cpml != 0 || global_has_att != 0 || global_max_damping != 0.0) {
        if (rank == 0) {
            std::cerr << "FAIL: Partition must have zero damping and no C-PML/attenuation\n";
        }
        return 1;
    }

    GlobalStiffnessContext ctx;
    ctx.init(input_part, rank, nprocs);
    const int n_shared = static_cast<int>(ctx.count_shared_global_nodes());

    if (rank == 0) {
        std::cout << "  ngll=" << ctx.ngll << " n_global_node=" << ctx.n_global_node
                  << " n_global_dof=" << ctx.n_global_dof << " shared_nodes=" << n_shared << "\n";
    }
    if (nprocs == 2 && n_shared <= 0) {
        if (rank == 0) {
            std::cerr << "FAIL: 2-rank partition has no shared nodes\n";
        }
        return 1;
    }

    // 1. Random vectors x, y with fixed seed 20261225
    std::mt19937_64 rng(kRandomSeed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double> vector_x(ctx.n_global_dof);
    std::vector<double> vector_y(ctx.n_global_dof);
    for (int dof = 0; dof < ctx.n_global_dof; ++dof) {
        vector_x[dof] = uniform(rng);
        vector_y[dof] = uniform(rng);
    }

    std::vector<double> stiffness_x;
    std::vector<double> stiffness_y;
    double shared_err_x = 0.0;
    double shared_err_y = 0.0;
    ctx.apply_stiffness(vector_x, stiffness_x, &shared_err_x);
    ctx.apply_stiffness(vector_y, stiffness_y, &shared_err_y);

    const double norm_x = vector_norm(vector_x);
    const double norm_y = vector_norm(vector_y);
    const double norm_kx = vector_norm(stiffness_x);
    const double norm_ky = vector_norm(stiffness_y);
    const double x_dot_ky = dot_product(vector_x, stiffness_y);
    const double y_dot_kx = dot_product(vector_y, stiffness_x);
    const double x_dot_kx = dot_product(vector_x, stiffness_x);
    const double y_dot_ky = dot_product(vector_y, stiffness_y);
    const double sym_rel_err =
        std::abs(x_dot_ky - y_dot_kx) / (norm_x * norm_ky + norm_y * norm_kx);
    const double psd_ratio_x = x_dot_kx / (norm_x * norm_kx);
    const double psd_ratio_y = y_dot_ky / (norm_y * norm_ky);

    if (rank == 0) {
        std::cout << "  random_sym_rel_err=" << sym_rel_err << " (limit " << kSymmetryTol << ")\n";
        std::cout << "  random_psd_x=" << psd_ratio_x << " random_psd_y=" << psd_ratio_y
                  << " (limit >= -" << kSymmetryTol << ")\n";
        std::cout << "  shared_node_max_diff=" << std::max(shared_err_x, shared_err_y) << "\n";
    }
    if (!std::isfinite(sym_rel_err) || sym_rel_err > kSymmetryTol)
        failures += 1;
    if (!std::isfinite(psd_ratio_x) || psd_ratio_x < -kSymmetryTol)
        failures += 1;
    if (!std::isfinite(psd_ratio_y) || psd_ratio_y < -kSymmetryTol)
        failures += 1;

    // 2. Linear displacement field energy vs independent GLL quadrature of analytical strain
    // energy
    const double grad_matrix[3][3] = {
        {1.2e-4, -0.7e-4, 0.5e-4},
        {0.3e-4, -0.9e-4, 1.1e-4},
        {-0.4e-4, 0.8e-4, 0.6e-4},
    };
    const double translation[3] = {0.02, -0.01, 0.03};
    std::vector<double> linear_disp(ctx.n_global_dof);
    for (int node_id = 0; node_id < ctx.n_global_node; ++node_id) {
        const double coord_x = ctx.global_coords[node_id * 3 + 0];
        const double coord_y = ctx.global_coords[node_id * 3 + 1];
        const double coord_z = ctx.global_coords[node_id * 3 + 2];
        for (int comp = 0; comp < 3; ++comp) {
            linear_disp[node_id * 3 + comp] = translation[comp] + grad_matrix[comp][0] * coord_x +
                                              grad_matrix[comp][1] * coord_y +
                                              grad_matrix[comp][2] * coord_z;
        }
    }

    std::vector<double> stiffness_linear;
    ctx.apply_stiffness(linear_disp, stiffness_linear);
    const double linear_quad = dot_product(linear_disp, stiffness_linear);
    const double norm_lin = vector_norm(linear_disp);
    const double norm_klin = vector_norm(stiffness_linear);
    const double psd_ratio_lin = linear_quad / (norm_lin * norm_klin);

    double analytic_strain[3][3] = {};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            analytic_strain[row][col] = 0.5 * (grad_matrix[row][col] + grad_matrix[col][row]);
        }
    }
    const double trace_eps = analytic_strain[0][0] + analytic_strain[1][1] + analytic_strain[2][2];
    double eps_fro_sq = 0.0;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            eps_fro_sq += analytic_strain[row][col] * analytic_strain[row][col];
        }
    }

    double local_energy_quad = 0.0;
    const int ngll = ctx.ngll;
    for (int cell = 0; cell < ctx.part.n_local_cell; ++cell) {
        for (int i = 0; i < ngll; ++i) {
            for (int j = 0; j < ngll; ++j) {
                for (int k = 0; k < ngll; ++k) {
                    const size_t flat_idx = static_cast<size_t>(cell) * ctx.n_node_per_cell +
                                            static_cast<size_t>((i * ngll + j) * ngll + k);
                    const double lambda_val = ctx.part.lambda_[flat_idx];
                    const double mu_val = ctx.part.mu_[flat_idx];
                    const double energy_density =
                        0.5 * lambda_val * trace_eps * trace_eps + mu_val * eps_fro_sq;
                    const double quad_weight = static_cast<double>(ctx.gll_weight_1d[i]) *
                                               static_cast<double>(ctx.gll_weight_1d[j]) *
                                               static_cast<double>(ctx.gll_weight_1d[k]) *
                                               static_cast<double>(ctx.part.jacobian[flat_idx]);
                    local_energy_quad += energy_density * quad_weight;
                }
            }
        }
    }
    double analytic_energy = 0.0;
    MPI_Allreduce(&local_energy_quad, &analytic_energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double two_analytic_energy = 2.0 * analytic_energy;
    const double linear_energy_rel_err =
        std::abs(linear_quad - two_analytic_energy) / two_analytic_energy;

    if (rank == 0) {
        std::cout << "  linear_uTKu=" << linear_quad << " two_E_analytic=" << two_analytic_energy
                  << " rel_err=" << linear_energy_rel_err << " (limit " << kEnergyTol << ")\n";
        std::cout << "  linear_psd=" << psd_ratio_lin << "\n";
    }
    if (!std::isfinite(linear_energy_rel_err) || linear_energy_rel_err > kEnergyTol)
        failures += 1;
    if (!std::isfinite(psd_ratio_lin) || psd_ratio_lin < -kSymmetryTol)
        failures += 1;

    // 3. Full matrix assembly via global unit basis vectors
    Eigen::MatrixXd stiffness_matrix(ctx.n_global_dof, ctx.n_global_dof);
    std::vector<double> basis(ctx.n_global_dof, 0.0);
    std::vector<double> column;
    for (int col = 0; col < ctx.n_global_dof; ++col) {
        basis[col] = 1.0;
        ctx.apply_stiffness(basis, column);
        basis[col] = 0.0;
        if (rank == 0) {
            for (int row = 0; row < ctx.n_global_dof; ++row) {
                stiffness_matrix(row, col) = column[row];
            }
        }
    }

    if (rank == 0) {
        const Eigen::MatrixXd asym = stiffness_matrix - stiffness_matrix.transpose();
        const double mat_fro = stiffness_matrix.norm();
        const double mat_sym_rel_err = asym.norm() / mat_fro;
        Eigen::Index max_row = 0;
        Eigen::Index max_col = 0;
        const double max_asym_entry = asym.cwiseAbs().maxCoeff(&max_row, &max_col);
        std::cout << "  full_matrix_size=" << ctx.n_global_dof << "x" << ctx.n_global_dof
                  << " fro_norm=" << mat_fro << " sym_rel_err=" << mat_sym_rel_err
                  << " max_asym=" << max_asym_entry << " at (" << max_row << "," << max_col
                  << ") node=(" << max_row / 3 << "," << max_col / 3 << ")\n";
        if (!std::isfinite(mat_sym_rel_err) || mat_sym_rel_err > kSymmetryTol)
            failures += 1;

        const Eigen::MatrixXd sym_matrix = 0.5 * (stiffness_matrix + stiffness_matrix.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(sym_matrix);
        if (solver.info() != Eigen::Success) {
            std::cerr << "FAIL: SelfAdjointEigenSolver failed\n";
            failures += 1;
        } else {
            const Eigen::VectorXd eigenvalues = solver.eigenvalues();
            const double lambda_max = eigenvalues(eigenvalues.size() - 1);
            const double lambda_min = eigenvalues(0);
            const double zero_tol = kZeroEigenTolFactor * lambda_max;
            int zero_mode_count = 0;
            int neg_mode_count = 0;
            for (Eigen::Index idx = 0; idx < eigenvalues.size(); ++idx) {
                if (std::abs(eigenvalues(idx)) <= zero_tol) {
                    zero_mode_count += 1;
                } else if (eigenvalues(idx) < -zero_tol) {
                    neg_mode_count += 1;
                }
            }
            std::cout << "  lambda_min=" << lambda_min << " lambda_max=" << lambda_max
                      << " zero_tol=" << zero_tol << " zero_modes=" << zero_mode_count
                      << " neg_modes=" << neg_mode_count << "\n";
            std::cout << "  first_8_eigs:";
            for (int idx = 0; idx < 8 && idx < eigenvalues.size(); ++idx) {
                std::cout << " " << eigenvalues(idx);
            }
            std::cout << "\n";
            if (zero_mode_count != 6 || neg_mode_count != 0 || eigenvalues(6) <= zero_tol) {
                failures += 1;
            }

            // Explicit projection of the 6 near-zero numerical eigenvectors onto the
            // analytical 6D rigid-body subspace (3 translations + 3 infinitesimal rotations).
            Eigen::MatrixXd rigid_basis(ctx.n_global_dof, 6);
            rigid_basis.setZero();
            double center_x = 0.0;
            double center_y = 0.0;
            double center_z = 0.0;
            for (int node_id = 0; node_id < ctx.n_global_node; ++node_id) {
                center_x += static_cast<double>(ctx.global_coords[node_id * 3 + 0]);
                center_y += static_cast<double>(ctx.global_coords[node_id * 3 + 1]);
                center_z += static_cast<double>(ctx.global_coords[node_id * 3 + 2]);
            }
            const double inv_node_count = 1.0 / static_cast<double>(ctx.n_global_node);
            center_x *= inv_node_count;
            center_y *= inv_node_count;
            center_z *= inv_node_count;
            for (int node_id = 0; node_id < ctx.n_global_node; ++node_id) {
                const double rel_x =
                    static_cast<double>(ctx.global_coords[node_id * 3 + 0]) - center_x;
                const double rel_y =
                    static_cast<double>(ctx.global_coords[node_id * 3 + 1]) - center_y;
                const double rel_z =
                    static_cast<double>(ctx.global_coords[node_id * 3 + 2]) - center_z;
                const int row = node_id * 3;
                // Translations
                rigid_basis(row + 0, 0) = 1.0;
                rigid_basis(row + 1, 1) = 1.0;
                rigid_basis(row + 2, 2) = 1.0;
                // Infinitesimal rotations: e_axis x (x - center)
                rigid_basis(row + 1, 3) = -rel_z;
                rigid_basis(row + 2, 3) = rel_y;
                rigid_basis(row + 0, 4) = rel_z;
                rigid_basis(row + 2, 4) = -rel_x;
                rigid_basis(row + 0, 5) = -rel_y;
                rigid_basis(row + 1, 5) = rel_x;
            }
            Eigen::HouseholderQR<Eigen::MatrixXd> rigid_qr(rigid_basis);
            const Eigen::MatrixXd rigid_ortho =
                rigid_qr.householderQ() * Eigen::MatrixXd::Identity(ctx.n_global_dof, 6);
            const Eigen::MatrixXd zero_eigenvectors = solver.eigenvectors().leftCols(6);
            const Eigen::MatrixXd overlap = rigid_ortho.transpose() * zero_eigenvectors;
            const Eigen::MatrixXd projection_residual = zero_eigenvectors - rigid_ortho * overlap;
            const double subspace_err = projection_residual.norm() / std::sqrt(6.0);
            const Eigen::JacobiSVD<Eigen::MatrixXd> overlap_svd(overlap);
            const double min_cos_angle = overlap_svd.singularValues().minCoeff();
            const double principal_angle_defect = 1.0 - min_cos_angle;
            std::cout << "  rigid_subspace_err=" << subspace_err
                      << " min_cos_angle=" << min_cos_angle
                      << " principal_angle_defect=" << principal_angle_defect << " (limit "
                      << kMatrixTol << ")\n";
            if (!std::isfinite(subspace_err) || subspace_err > kMatrixTol ||
                !std::isfinite(principal_angle_defect) || principal_angle_defect > kMatrixTol) {
                failures += 1;
            }
        }

        if (!save_matrix_path.empty()) {
            if (!save_matrix_binary(save_matrix_path, stiffness_matrix)) {
                std::cerr << "FAIL: could not save matrix to " << save_matrix_path << "\n";
                failures += 1;
            }
        }

        if (!compare_matrix_path.empty()) {
            Eigen::MatrixXd ref_matrix;
            if (!load_matrix_binary(compare_matrix_path, ref_matrix) ||
                ref_matrix.rows() != stiffness_matrix.rows() ||
                ref_matrix.cols() != stiffness_matrix.cols()) {
                std::cerr << "FAIL: could not load matching reference matrix from "
                          << compare_matrix_path << "\n";
                failures += 1;
            } else {
                const Eigen::MatrixXd diff = stiffness_matrix - ref_matrix;
                const double rel_diff = diff.norm() / ref_matrix.norm();
                Eigen::Index diff_row = 0;
                Eigen::Index diff_col = 0;
                const double max_diff = diff.cwiseAbs().maxCoeff(&diff_row, &diff_col);
                std::cout << "  rank1_vs_rank2_rel_diff=" << rel_diff << " (limit " << kMatrixTol
                          << ") max_entry_diff=" << max_diff << " at (" << diff_row << ","
                          << diff_col << ") node=(" << diff_row / 3 << "," << diff_col / 3
                          << ")\n";
                if (!std::isfinite(rel_diff) || rel_diff > kMatrixTol) {
                    failures += 1;
                }
            }
        }
    }

    MPI_Bcast(&failures, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    std::string verify_dir;
    std::string save_matrix_path;
    std::string compare_matrix_path;
    bool cli_mode = false;
    for (int idx = 1; idx < argc; ++idx) {
        const std::string arg = argv[idx];
        if (arg == "--verify-dir" && idx + 1 < argc) {
            verify_dir = argv[++idx];
            cli_mode = true;
        } else if (arg == "--save-matrix" && idx + 1 < argc) {
            save_matrix_path = argv[++idx];
        } else if (arg == "--compare-matrix" && idx + 1 < argc) {
            compare_matrix_path = argv[++idx];
        }
    }

    int exit_code = 0;
    if (cli_mode) {
        try {
            const std::string part_path =
                verify_dir + "/partition_" + std::to_string(rank) + ".h5";
            const sem::RankData part = sem::read_partition(part_path, rank);
            exit_code =
                run_group1_verification(part, rank, nprocs, save_matrix_path, compare_matrix_path);
        } catch (const std::exception& exc) {
            std::cerr << "ERROR (rank " << rank << "): " << exc.what() << "\n";
            exit_code = 1;
        }
    } else {
        exit_code = Catch::Session().run(argc, argv);
    }

    MPI_Finalize();
    return exit_code;
}

TEST_CASE("Global elastic stiffness symmetry, PSD, and linear strain energy", "[stiffness][mpi]") {
    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs > 2) {
        SKIP("Designed for 1 or 2 MPI ranks");
    }

    // Use order 4 (2x2x2) with fast bilinear/PSD/energy checks; full 2187x2187 eigen spectrum
    // is run via --verify-dir CLI mode in FP64 Release/Debug verification.
    const sem::RankData part = build_inmemory_2x2x2_partition(rank, nprocs, 4);
    GlobalStiffnessContext ctx;
    ctx.init(part, rank, nprocs);
    REQUIRE(ctx.n_global_node == kExpectedGlobalNodes);
    REQUIRE(ctx.n_global_dof == kExpectedGlobalDofs);
    if (nprocs == 2) {
        REQUIRE(ctx.count_shared_global_nodes() == 81.0);
    }

    std::mt19937_64 rng(kRandomSeed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double> vector_x(ctx.n_global_dof);
    std::vector<double> vector_y(ctx.n_global_dof);
    for (int dof = 0; dof < ctx.n_global_dof; ++dof) {
        vector_x[dof] = uniform(rng);
        vector_y[dof] = uniform(rng);
    }

    std::vector<double> stiffness_x;
    std::vector<double> stiffness_y;
    double shared_err = 0.0;
    ctx.apply_stiffness(vector_x, stiffness_x, &shared_err);
    ctx.apply_stiffness(vector_y, stiffness_y);

    const double norm_x = vector_norm(vector_x);
    const double norm_y = vector_norm(vector_y);
    const double norm_kx = vector_norm(stiffness_x);
    const double norm_ky = vector_norm(stiffness_y);
    const double sym_err =
        std::abs(dot_product(vector_x, stiffness_y) - dot_product(vector_y, stiffness_x)) /
        (norm_x * norm_ky + norm_y * norm_kx);
    const double psd_x = dot_product(vector_x, stiffness_x) / (norm_x * norm_kx);
    const double psd_y = dot_product(vector_y, stiffness_y) / (norm_y * norm_ky);

#ifdef SEM_DOUBLE_PRECISION
    const double sym_limit = kSymmetryTol;
#else
    const double sym_limit = 1.0e-5;
#endif
    REQUIRE(sym_err <= sym_limit);
    REQUIRE(psd_x >= -sym_limit);
    REQUIRE(psd_y >= -sym_limit);
    if (nprocs == 2) {
        REQUIRE(shared_err <= sym_limit * norm_kx);
    }

    // Linear displacement field check
    const double grad_matrix[3][3] = {
        {1.2e-4, -0.7e-4, 0.5e-4},
        {0.3e-4, -0.9e-4, 1.1e-4},
        {-0.4e-4, 0.8e-4, 0.6e-4},
    };
    const double translation[3] = {0.02, -0.01, 0.03};
    std::vector<double> linear_disp(ctx.n_global_dof);
    for (int node_id = 0; node_id < ctx.n_global_node; ++node_id) {
        const double coord_x = ctx.global_coords[node_id * 3 + 0];
        const double coord_y = ctx.global_coords[node_id * 3 + 1];
        const double coord_z = ctx.global_coords[node_id * 3 + 2];
        for (int comp = 0; comp < 3; ++comp) {
            linear_disp[node_id * 3 + comp] = translation[comp] + grad_matrix[comp][0] * coord_x +
                                              grad_matrix[comp][1] * coord_y +
                                              grad_matrix[comp][2] * coord_z;
        }
    }
    std::vector<double> stiffness_linear;
    ctx.apply_stiffness(linear_disp, stiffness_linear);
    const double linear_quad = dot_product(linear_disp, stiffness_linear);
    double analytic_strain[3][3] = {};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            analytic_strain[row][col] = 0.5 * (grad_matrix[row][col] + grad_matrix[col][row]);
        }
    }
    const double trace_eps = analytic_strain[0][0] + analytic_strain[1][1] + analytic_strain[2][2];
    double eps_fro_sq = 0.0;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            eps_fro_sq += analytic_strain[row][col] * analytic_strain[row][col];
        }
    }
    const double density_val = 2500.0;
    const double vp_val = 4000.0;
    const double vs_val = 2300.0;
    const double mu_val = density_val * vs_val * vs_val;
    const double lambda_val = density_val * (vp_val * vp_val - 2.0 * vs_val * vs_val);
    const double two_analytic_energy =
        2.0 * (200.0 * 200.0 * 200.0) *
        (0.5 * lambda_val * trace_eps * trace_eps + mu_val * eps_fro_sq);
    const double energy_err = std::abs(linear_quad - two_analytic_energy) / two_analytic_energy;
#ifdef SEM_DOUBLE_PRECISION
    REQUIRE(energy_err <= kEnergyTol);
#else
    REQUIRE(energy_err <= 1.0e-3);
#endif
}
