// forward/share/src/solver.cpp
#include "sem/solver.hpp"

#ifndef SEM_NO_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sem/assembly.hpp"
#ifdef SEM_WITH_CUDA
#include <cuda_runtime.h>

#include "sem/cuda_step.hpp"
#endif
#include "sem/attenuation.hpp"
#include "sem/element.hpp"
#include "sem/exchange.hpp"
#include "sem/gll.hpp"
#include "sem/io.hpp"
#include "sem/logger.hpp"
#include "sem/pml.hpp"
#include "sem/record.hpp"
#include "sem/restart.hpp"
#include "sem/station.hpp"
#include "sem/types.hpp"

namespace sem {

namespace {

#if defined(SEM_ENABLE_DIAGNOSTICS) || defined(DEBUG)
struct ForwardProfile {
    bool enabled = std::getenv("SEM_FORWARD_PROFILE") != nullptr;
    std::chrono::steady_clock::time_point total_start = std::chrono::steady_clock::now();
    double config_read_s = 0.0;
    double partition_read_s = 0.0;
    double setup_s = 0.0;
    double cpml_displacement_state_s = 0.0;
    double cpml_displacement_memory_s = 0.0;
    double cpml_strain_memory_s = 0.0;
    double newmark_predict_s = 0.0;
    double displacement_exchange_s = 0.0;
    double gather_s = 0.0;
    double element_residual_s = 0.0;
    double cpml_acceleration_s = 0.0;
    double source_injection_s = 0.0;
    double scatter_s = 0.0;
    double residual_exchange_s = 0.0;
    double newmark_correct_s = 0.0;
    double restart_io_s = 0.0;
    double snapshot_state_copy_s = 0.0;
    double snapshot_gather_s = 0.0;
    double snapshot_strain_s = 0.0;
    double snapshot_write_s = 0.0;
    double output_close_s = 0.0;
};

static double elapsed_since(const std::chrono::steady_clock::time_point& started_at) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at).count();
}

static void print_profile(Logger& logger, const ForwardProfile& profile) {
    if (!profile.enabled)
        return;
    const double total_s = elapsed_since(profile.total_start);
    const std::pair<const char*, double> stages[] = {
        {"config_read", profile.config_read_s},
        {"partition_read", profile.partition_read_s},
        {"setup", profile.setup_s},
        {"cpml_displacement_state", profile.cpml_displacement_state_s},
        {"cpml_displacement_memory", profile.cpml_displacement_memory_s},
        {"cpml_strain_memory", profile.cpml_strain_memory_s},
        {"newmark_predict", profile.newmark_predict_s},
        {"displacement_exchange", profile.displacement_exchange_s},
        {"gather", profile.gather_s},
        {"element_residual", profile.element_residual_s},
        {"cpml_acceleration", profile.cpml_acceleration_s},
        {"source_injection", profile.source_injection_s},
        {"scatter", profile.scatter_s},
        {"residual_exchange", profile.residual_exchange_s},
        {"newmark_correct", profile.newmark_correct_s},
        {"restart_io", profile.restart_io_s},
        {"snapshot_state_copy", profile.snapshot_state_copy_s},
        {"snapshot_gather", profile.snapshot_gather_s},
        {"snapshot_strain", profile.snapshot_strain_s},
        {"snapshot_write", profile.snapshot_write_s},
        {"output_close", profile.output_close_s},
    };
    double measured_s = 0.0;
    for (const auto& stage : stages)
        measured_s += stage.second;
    for (const auto& stage : stages) {
        const double percent = total_s > 0.0 ? 100.0 * stage.second / total_s : 0.0;
        std::ostringstream line;
        line << "[profile] stage=" << stage.first << " seconds=" << std::fixed
             << std::setprecision(6) << stage.second << " percent=" << std::setprecision(3)
             << percent << "%";
        logger.info(line.str());
    }
    const double unclassified_s = std::max(0.0, total_s - measured_s);
    const double unclassified_percent = total_s > 0.0 ? 100.0 * unclassified_s / total_s : 0.0;
    std::ostringstream unclassified;
    unclassified << "[profile] stage=unclassified seconds=" << std::fixed << std::setprecision(6)
                 << unclassified_s << " percent=" << std::setprecision(3) << unclassified_percent
                 << "%";
    logger.info(unclassified.str());
    logger.info("[profile] total seconds=" + std::to_string(total_s));
}

#ifdef SEM_WITH_CUDA
struct CudaStepProfile {
    explicit CudaStepProfile(bool is_enabled) : enabled(is_enabled) {
        if (!enabled)
            return;
        for (auto& event : events)
            SEM_CUDA_CHECK(cudaEventCreate(&event));
    }

    ~CudaStepProfile() {
        if (!enabled)
            return;
        for (auto& event : events)
            cudaEventDestroy(event);
    }

    void record(size_t boundary) {
        if (enabled)
            SEM_CUDA_CHECK(cudaEventRecord(events[boundary]));
    }

    void accumulate(ForwardProfile& profile, bool has_displacement_exchange,
                    bool has_residual_exchange) {
        if (!enabled)
            return;
        SEM_CUDA_CHECK(cudaEventSynchronize(events.back()));
        const auto seconds = [&](size_t begin, size_t end) {
            float elapsed_ms = 0.0f;
            SEM_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, events[begin], events[end]));
            return static_cast<double>(elapsed_ms) / 1000.0;
        };
        profile.newmark_predict_s += seconds(0, 1);
        if (!has_displacement_exchange)
            profile.displacement_exchange_s += seconds(1, 2);
        profile.cpml_displacement_state_s += seconds(2, 3);
        profile.cpml_displacement_memory_s += seconds(3, 4);
        profile.cpml_strain_memory_s += seconds(4, 5);
        profile.gather_s += seconds(5, 6);
        profile.element_residual_s += seconds(6, 7);
        profile.cpml_acceleration_s += seconds(7, 8);
        profile.source_injection_s += seconds(8, 9);
        profile.scatter_s += seconds(9, 10);
        if (!has_residual_exchange)
            profile.residual_exchange_s += seconds(10, 11);
        profile.newmark_correct_s += seconds(11, 12);
    }

    bool enabled = false;
    std::array<cudaEvent_t, 13> events{};
};
#endif

#define SEM_PROFILE_ENABLED(profile) ((profile).enabled)
#define SEM_PROFILE_START(name) auto name = std::chrono::steady_clock::now()
#define SEM_PROFILE_RESTART(name) name = std::chrono::steady_clock::now()
#define SEM_PROFILE_ACCUMULATE(field, started_at) field += elapsed_since(started_at)
#ifdef SEM_WITH_CUDA
#define SEM_CUDA_PROFILE_CREATE(name, profile) CudaStepProfile name((profile).enabled)
#define SEM_CUDA_PROFILE_RECORD(name, boundary) name.record(boundary)
#define SEM_CUDA_PROFILE_ACCUMULATE(name, profile, displacement_exchange, residual_exchange) \
    name.accumulate(profile, displacement_exchange, residual_exchange)
#endif
#else
struct ForwardProfile {};
inline void print_profile(Logger&, const ForwardProfile&) {}
#define SEM_PROFILE_ENABLED(profile) false
#define SEM_PROFILE_START(name)
#define SEM_PROFILE_RESTART(name)
#define SEM_PROFILE_ACCUMULATE(field, started_at)
#ifdef SEM_WITH_CUDA
#define SEM_CUDA_PROFILE_CREATE(name, profile)
#define SEM_CUDA_PROFILE_RECORD(name, boundary)
#define SEM_CUDA_PROFILE_ACCUMULATE(name, profile, displacement_exchange, residual_exchange)
#endif
#endif

// Newmark explicit predict step: predicted = displacement + dt*velocity +
// (dt^2/2)*(1-2*beta)*acceleration
inline void newmark_predict(sem::Real solver_dt, sem::Real beta,
                            const std::vector<sem::Real>& displacement,
                            const std::vector<sem::Real>& velocity,
                            const std::vector<sem::Real>& acceleration,
                            std::vector<sem::Real>& displacement_tilde) {
    for (size_t i = 0; i < displacement.size(); ++i) {
        displacement_tilde[i] =
            displacement[i] + solver_dt * velocity[i] +
            (0.5f * solver_dt * solver_dt * (1.0f - 2.0f * beta)) * acceleration[i];
    }
}

// Newmark correct: acceleration_new = mass^-1 * residual; commit predictor and update velocity
inline void newmark_correct(sem::Real solver_dt, sem::Real beta, sem::Real gamma,
                            const std::vector<sem::Real>& mass,
                            std::vector<sem::Real>& displacement, std::vector<sem::Real>& velocity,
                            std::vector<sem::Real>& acceleration,
                            std::vector<sem::Real>& residual) {
    for (size_t i = 0; i < residual.size(); ++i) {
        sem::Real node_mass = mass[i / 3];
        if (node_mass <= 0.0f) {
            acceleration[i] = 0.0f;
            continue;
        }
        sem::Real acceleration_old = acceleration[i];
        sem::Real acceleration_new = residual[i] / node_mass;
        displacement[i] +=
            solver_dt * velocity[i] +
            solver_dt * solver_dt * ((0.5f - beta) * acceleration_old + beta * acceleration_new);
        velocity[i] += solver_dt * ((1.0f - gamma) * acceleration_old + gamma * acceleration_new);
        acceleration[i] = acceleration_new;
    }
}

}  // anonymous namespace

/// Main forward time-integration loop (CG-SEM global DOF).
int run_forward(const RunOptions& options) {
    const std::string& config_path = options.config_path;
    const std::string& partition_dir = options.partitions_dir;
    const std::string& output_dir = options.output_dir;
    const bool resume_mode = options.resume_mode;
    const int effective_nprocs = options.effective_nprocs;
    int rank = 0;
    int nprocs = 1;
#ifndef SEM_NO_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#endif
    int eff_nprocs = nprocs;
    if (effective_nprocs > 0 && effective_nprocs < nprocs)
        eff_nprocs = effective_nprocs;

    Logger logger(rank);
    ForwardProfile profile;
    if (SEM_PROFILE_ENABLED(profile))
        logger.info("Performance profiling enabled (SEM_FORWARD_PROFILE=1)");
#ifdef SEM_NO_MPI
    logger.info("single process, output_dir=" + output_dir);
#else
    if (eff_nprocs < nprocs) {
        logger.info(std::to_string(nprocs) + " MPI ranks (reduced to " +
                    std::to_string(eff_nprocs) + " effective), output_dir=" + output_dir);
    } else {
        logger.info(std::to_string(nprocs) + " MPI ranks, output_dir=" + output_dir);
    }
#endif

    try {
        // === Read config (all ranks read same file) ===
        auto t_io = std::chrono::steady_clock::now();
        ConfigData cfg = read_config(config_path);
        const bool periodic = cfg.periodic_mode != 0;
        if (periodic && (cfg.periodic_ranks != nprocs || eff_nprocs != nprocs))
            throw std::runtime_error("Periodic MPI rank count must match the partition count");

        int ngll = cfg.polynomial_order + 1;
        auto io_elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io).count();
        SEM_PROFILE_ACCUMULATE(profile.config_read_s, t_io);
        SEM_FORWARD_DEBUG_LOG(logger, "  config read: " + std::to_string(io_elapsed) + "s");
        SEM_FORWARD_DEBUG_LOG(logger,
                              "  polynomial_order=" + std::to_string(cfg.polynomial_order) +
                                  " ngll=" + std::to_string(ngll));
        SEM_FORWARD_DEBUG_LOG(logger, "  solver_dt=" + std::to_string(cfg.solver_dt) +
                                          " nsteps=" + std::to_string(cfg.nsteps));
        SEM_FORWARD_DEBUG_LOG(logger, "  snapshot_stride=" + std::to_string(cfg.snapshot_stride) +
                                          " precision=" + cfg.snapshot_precision);

        // === Read partition(s) for this rank ===
        t_io = std::chrono::steady_clock::now();
        RankData part;
        if (eff_nprocs == 1) {
            // Single effective rank: merge all partitions into full domain
            part = read_partition_all(partition_dir);
            SEM_FORWARD_DEBUG_LOG(logger, "  merged " + std::to_string(part.n_local_cell) +
                                              " elements from all partitions");
        } else if (eff_nprocs < nprocs) {
            // Reduced effective ranks: block-distribute partitions
            int eff_rank = rank % eff_nprocs;
            part = read_partition_range(partition_dir, eff_rank, eff_nprocs);
            SEM_FORWARD_DEBUG_LOG(logger, "  effective rank " + std::to_string(eff_rank) + ": " +
                                              std::to_string(part.n_local_cell) + " elements");
        } else {
            std::string partition_path =
                partition_dir + "/partition_" + std::to_string(rank) + ".h5";
            part = read_partition(partition_path, rank);
        }
        io_elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io).count();
        SEM_PROFILE_ACCUMULATE(profile.partition_read_s, t_io);
        SEM_FORWARD_DEBUG_LOG(logger, "  partition read: " + std::to_string(io_elapsed) + "s");
        SEM_PROFILE_START(setup_start);

        int n_local_cell = part.n_local_cell;
        int n_node = ngll * ngll * ngll;
        int n_local_cell_dof =
            n_local_cell * n_node * 3;  // element-local DOF for kernel temp arrays

        // Use global DOF numbering (CG-SEM assembly).
        bool use_global_dof = (part.n_rank_node > 0 && !part.local_cell2rank_node.empty());
        if (!use_global_dof) {
            throw std::runtime_error(
                "CG-SEM global DOF mapping (local_cell2rank_node) is required");
        }
        int n_rank_dof = part.n_rank_node * 3;

        logger.info("  n_local_cell=" + std::to_string(n_local_cell) +
                    " n_gll_per_elem=" + std::to_string(n_node) +
                    (use_global_dof ? " n_rank_node=" + std::to_string(part.n_rank_node)
                                    : " dofs=" + std::to_string(n_local_cell_dof)));

        // Memory estimate
        size_t mem_bytes =
            n_rank_dof * 4 * sizeof(sem::Real);  // displacement, velocity, acceleration, residual
        mem_bytes +=
            n_local_cell_dof * 4 *
            sizeof(sem::Real);  // element-local displacement/velocity/acceleration/residual
        double mem_mb = static_cast<double>(mem_bytes) / (1024.0 * 1024.0);
        SEM_FORWARD_DEBUG_LOG(logger, "  est memory (state): " + std::to_string(mem_mb) + " MB");

        // === GLL quadrature ===
        std::vector<sem::Real> gll_pts = gll_nodes(cfg.polynomial_order);
        std::vector<sem::Real> gll_wts = gll_weights(cfg.polynomial_order, gll_pts);
        std::vector<sem::Real> derivative_matrix =
            gll_derivative_matrix(cfg.polynomial_order, gll_pts);

        // === Allocate state vectors ===
        // Global-sized arrays for CG-SEM (or element-local for backward compat).
        // Element-local temp arrays for the element kernel.

        std::vector<sem::Real> displacement(n_rank_dof, 0.0);
        std::vector<sem::Real> velocity(n_rank_dof, 0.0);
        std::vector<sem::Real> acceleration(n_rank_dof, 0.0);
        std::vector<sem::Real> residual(n_rank_dof, 0.0);            // global residual
        std::vector<sem::Real> displacement_tilde(n_rank_dof, 0.0);  // predicted displacement

        // Element-local temp arrays for kernel (always element-local)
        std::vector<sem::Real> local_cell_displacement(n_local_cell_dof, 0.0);
        std::vector<sem::Real> local_cell_residual(n_local_cell_dof, 0.0);
#ifdef SEM_WITH_CUDA
        CudaDeviceState gpu_state;
#endif

        // === Use precomputed exchange patterns from partition file ===
        // These contain send_dof and recv_dof indices for shared interface nodes.
        // With local_cell2rank_node-based global DOF (Phase 0.3), these are node_id*3+dir
        // indices. Without local_cell2rank_node (legacy), these are element-local
        // (elem*n_node+node)*3+dir.
        const auto& exchange_patterns = part.exchange_patterns;

        // === Assemble global mass and damping (one-time, at startup) ===
        // When local_cell2rank_node is available, element-local mass/damping values are
        // scattered to global-sized arrays.  Mass accumulates (shared node
        // masses sum).  Damping follows "highest global cell id wins" — the
        // exact rule the single-rank/CUDA assembly produces by iterating all
        // elements in order; a cross-rank packed MAX reduction below makes
        // every rank use that same value at shared nodes (without it, each
        // rank damps its own copy of a shared node differently and the
        // copies diverge).
        std::vector<sem::Real> rank_node_mass(n_rank_dof / 3, 0.0);  // [n_rank_node] — node-sized
        std::vector<sem::Real> rank_node_damping(n_rank_dof / 3, 0.0);    // [n_rank_node]
        std::vector<int64_t> rank_node_damping_cell(n_rank_dof / 3, -1);  // winning cell id
        if (use_global_dof) {
            for (int e = 0; e < n_local_cell; ++e) {
                int64_t cell_id = part.local_cell_ids.empty() ? e : part.local_cell_ids[e];
                for (int n = 0; n < n_node; ++n) {
                    int node_id = part.local_cell2rank_node[e * n_node + n];
                    rank_node_mass[node_id] += part.mass[e * n_node + n];
                    if (cell_id >= rank_node_damping_cell[node_id]) {
                        rank_node_damping_cell[node_id] = cell_id;
                        rank_node_damping[node_id] = part.pml_damping[e * n_node + n];
                    }
                }
            }

            if (!exchange_patterns.empty()) {
                std::vector<sem::Real> mass_exchange(n_rank_dof, 0.0);
                for (int node_id = 0; node_id < part.n_rank_node; ++node_id) {
                    sem::Real node_mass = rank_node_mass[node_id];
                    mass_exchange[node_id * 3 + 0] = node_mass;
                    mass_exchange[node_id * 3 + 1] = node_mass;
                    mass_exchange[node_id * 3 + 2] = node_mass;
                }
                exchange_halo(exchange_patterns, mass_exchange, 3);
                for (int node_id = 0; node_id < part.n_rank_node; ++node_id) {
                    rank_node_mass[node_id] = mass_exchange[node_id * 3 + 0];
                }

                // Damping: pack (cell_id + damping/2) into one double and
                // MAX-reduce — the packed value orders by cell id first, so
                // the reduction implements "highest global cell id wins"
                // across ranks (identical to the single-rank/CUDA rule).
                std::vector<double> damping_exchange(n_rank_dof, 0.0);
                for (int node_id = 0; node_id < part.n_rank_node; ++node_id) {
                    double packed = static_cast<double>(rank_node_damping_cell[node_id]) +
                                    0.5 * rank_node_damping[node_id];
                    damping_exchange[node_id * 3 + 0] = packed;
                    damping_exchange[node_id * 3 + 1] = packed;
                    damping_exchange[node_id * 3 + 2] = packed;
                }
                exchange_halo_max(exchange_patterns, damping_exchange, 3);
                for (int node_id = 0; node_id < part.n_rank_node; ++node_id) {
                    double packed = damping_exchange[node_id * 3 + 0];
                    double cell = std::floor(packed);
                    rank_node_damping[node_id] = packed > 0.0 ? 2.0 * (packed - cell) : 0.0;
                }
            }
        }
        // === Compute node sharing count for shared-node averaging ===
        // Each shared GLL node may be owned by 2+ ranks. The u_tilde sync
        // averages the predicted displacement across all sharing ranks.
        // node_share_count[node] = 1 (self) + number of neighbor ranks that
        // also own this node (counted from exchange recv_dof patterns).
        std::vector<int> node_share_count(part.n_rank_node, 1);
        if (use_global_dof && !exchange_patterns.empty()) {
            for (const auto& pat : exchange_patterns) {
                std::set<int> nodes_in_pat;
                for (int dof_idx : pat.recv_dof_indices)
                    nodes_in_pat.insert(dof_idx / 3);
                for (int node_id : nodes_in_pat)
                    node_share_count[node_id]++;
            }
        }

        // === Initialize C-PML memory state ===
        if (part.has_cpml) {
            cpml_initialize(part, n_node);
            part.cpml_wall_nodes = cpml_wall_nodes(part, cfg);
            if (!exchange_patterns.empty()) {
                std::vector<double> markers(n_rank_dof);
                for (auto node : part.cpml_wall_nodes)
                    std::fill_n(markers.begin() + 3 * node, 3, 1.);
                exchange_halo_max(exchange_patterns, markers, 3);
                part.cpml_wall_nodes.clear();
                for (int node = 0; node < part.n_rank_node; ++node)
                    if (markers[3 * node])
                        part.cpml_wall_nodes.push_back(node);
            }
            logger.info("  constrained C-PML nodes=" +
                        std::to_string(part.cpml_wall_nodes.size()));
            SEM_FORWARD_DEBUG_LOG(logger,
                                  "  C-PML initialized: " + std::to_string(part.n_local_cell) +
                                      " elements, memory vars allocated");
        }

        // === Initialize SLS attenuation memory state ===
        if (part.has_attenuation) {
            int n_total_nodes = n_local_cell * n_node;
            part.rmemory_sls.resize(n_total_nodes * SLS::MEMORY_PER_NODE, 0.0);
            part.strain_old.resize(n_total_nodes * SLS::VOIGT_COMPONENTS, 0.0);

            // Precompute SLS coefficients from tau arrays
            part.sls_decay.resize(n_total_nodes * SLS::N_SLS);
            part.sls_forcing_mu.resize(n_total_nodes * SLS::N_SLS * SLS::FORCING_WEIGHTS);
            part.sls_forcing_kappa.resize(n_total_nodes * SLS::N_SLS * SLS::FORCING_WEIGHTS);
            SLS::precompute_sls_coefficients(
                part.tau_sigma.data(), part.tau_epsilon_mu.data(), part.tau_epsilon_kappa.data(),
                n_total_nodes, cfg.solver_dt, part.sls_decay.data(), part.sls_forcing_mu.data(),
                part.sls_forcing_kappa.data());

            SEM_FORWARD_DEBUG_LOG(
                logger, "  SLS attenuation initialized: " + std::to_string(n_total_nodes) +
                            " nodes, n_sls=" + std::to_string(SLS::N_SLS));
        }

        // === Initialize configurable wavefield record writer ===
        std::vector<int32_t> output_cell_local;
        std::vector<int64_t> output_cell_global_ids;
        std::vector<int32_t> output_node_rank;
        std::vector<int64_t> output_node_global_ids;
        std::vector<int32_t> output_cell2output_node;
        bool output_nodes_are_identity = false;
        std::unique_ptr<RecordWriter> record_writer;
        std::vector<sem::Real> wavefield_displacement;
        std::vector<sem::Real> wavefield_velocity;
        std::vector<sem::Real> wavefield_acceleration;
        std::vector<sem::Real> wavefield_cell_displacement;
        const auto& wf_cfg = cfg.wavefield_output;
        if (wf_cfg.enabled || options.observe_final) {
            output_cell_local.reserve(n_local_cell);
            output_cell_global_ids.reserve(n_local_cell);
            for (int e = 0; e < n_local_cell; ++e) {
                const bool is_pml_cell = !part.is_pml.empty() &&
                                         static_cast<size_t>(e) < part.is_pml.size() &&
                                         part.is_pml[e] != 0;
                if (wf_cfg.include_pml || !is_pml_cell) {
                    output_cell_local.push_back(static_cast<int32_t>(e));
                    output_cell_global_ids.push_back(part.local_cell_ids.empty()
                                                         ? static_cast<int64_t>(e)
                                                         : part.local_cell_ids[e]);
                }
            }

            // Build deduplicated rank-level node map matching CG-SEM runtime storage.
            std::vector<int32_t> rank_to_output_node(part.n_rank_node, -1);
            std::vector<int64_t> rank_to_global_node(part.n_rank_node, -1);
            const bool has_global_node_map =
                (part.local_cell2global_node.size() == part.local_cell2rank_node.size());
            for (int32_t local_cell : output_cell_local) {
                const size_t cell_base =
                    static_cast<size_t>(local_cell) * static_cast<size_t>(n_node);
                for (int n = 0; n < n_node; ++n) {
                    const int32_t rank_node = part.local_cell2rank_node[cell_base + n];
                    rank_to_output_node[rank_node] = 0;
                    if (rank_to_global_node[rank_node] < 0) {
                        rank_to_global_node[rank_node] =
                            has_global_node_map
                                ? static_cast<int64_t>(part.local_cell2global_node[cell_base + n])
                                : static_cast<int64_t>(rank_node);
                    }
                }
            }
            output_node_rank.reserve(part.n_rank_node);
            output_node_global_ids.reserve(part.n_rank_node);
            for (int32_t rank_node = 0; rank_node < part.n_rank_node; ++rank_node) {
                if (rank_to_output_node[rank_node] < 0)
                    continue;
                rank_to_output_node[rank_node] = static_cast<int32_t>(output_node_rank.size());
                output_node_rank.push_back(rank_node);
                output_node_global_ids.push_back(rank_to_global_node[rank_node]);
            }
            output_cell2output_node.resize(output_cell_local.size() * static_cast<size_t>(n_node));
            for (size_t out_idx = 0; out_idx < output_cell_local.size(); ++out_idx) {
                const size_t src_base =
                    static_cast<size_t>(output_cell_local[out_idx]) * static_cast<size_t>(n_node);
                const size_t dst_base = out_idx * static_cast<size_t>(n_node);
                for (int n = 0; n < n_node; ++n) {
                    output_cell2output_node[dst_base + n] =
                        rank_to_output_node[part.local_cell2rank_node[src_base + n]];
                }
            }
            output_nodes_are_identity =
                (static_cast<int>(output_node_rank.size()) == part.n_rank_node);

            if (wf_cfg.enabled) {
                record_writer = std::make_unique<RecordWriter>(
                    output_dir, rank, output_cell_local, output_cell_global_ids, output_node_rank,
                    output_node_global_ids, output_cell2output_node, n_local_cell,
                    part.n_rank_node, ngll, wf_cfg, part.source_partition_start,
                    part.source_partition_count);
                record_writer->write_map();
            }
            if (!output_nodes_are_identity) {
                const size_t node_vec_size = output_node_rank.size() * 3;
                if (wf_cfg.fields.displacement)
                    wavefield_displacement.resize(node_vec_size, 0.0);
                if (wf_cfg.fields.velocity)
                    wavefield_velocity.resize(node_vec_size, 0.0);
                if (wf_cfg.fields.acceleration)
                    wavefield_acceleration.resize(node_vec_size, 0.0);
            }
            if (wf_cfg.fields.any_element_local()) {
                wavefield_cell_displacement.resize(
                    output_cell_local.size() * static_cast<size_t>(n_node) * 3, 0.0);
            }
            logger.info(
                std::string(wf_cfg.enabled ? "  wavefield output: " : "  final diagnostics: ") +
                std::to_string(output_cell_local.size()) + "/" + std::to_string(n_local_cell) +
                " cells, " + std::to_string(output_node_rank.size()) + "/" +
                std::to_string(part.n_rank_node) +
                " nodes, include_pml=" + (wf_cfg.include_pml ? "true" : "false") +
                " stride=" + std::to_string(wf_cfg.stride) + " precision=" + wf_cfg.precision);
        }

        // === Initialize configurable station recorder ===
        std::unique_ptr<StationRecorder> station_recorder;
        const auto& st_cfg = cfg.station_output;
        if (st_cfg.enabled) {
            station_recorder = std::make_unique<StationRecorder>(
                output_dir, rank, eff_nprocs, ngll, cfg.solver_dt, st_cfg, part.local_cell_ids);
            int owned_counts[2] = {station_recorder->local_continuous_count(),
                                   station_recorder->local_strain_count()};
            int expected_strain = st_cfg.fields.any_element_local() ? st_cfg.n_strain_entries : 0;
            if (eff_nprocs == 1) {
                if (owned_counts[0] != st_cfg.n_stations || owned_counts[1] != expected_strain) {
                    throw std::runtime_error(
                        "Station ownership check failed (single rank): continuous " +
                        std::to_string(owned_counts[0]) + "/" + std::to_string(st_cfg.n_stations) +
                        ", strain " + std::to_string(owned_counts[1]) + "/" +
                        std::to_string(expected_strain));
                }
            }
#ifndef SEM_NO_MPI
            else {
                int global_counts[2] = {0, 0};
                MPI_Allreduce(owned_counts, global_counts, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                if (global_counts[0] != st_cfg.n_stations || global_counts[1] != expected_strain) {
                    throw std::runtime_error(
                        "Station ownership check failed across MPI ranks: continuous " +
                        std::to_string(global_counts[0]) + "/" +
                        std::to_string(st_cfg.n_stations) + ", strain " +
                        std::to_string(global_counts[1]) + "/" + std::to_string(expected_strain));
                }
            }
#endif
            logger.info("  station output: " + std::to_string(st_cfg.n_stations) +
                        " station(s), " + std::to_string(expected_strain) +
                        " strain entry/entries, stride=" + std::to_string(st_cfg.stride) +
                        " precision=" + st_cfg.precision);
        }

        // === Build source element lookup table ===
        // Map precomputed source element IDs (from config.h5) to local element indices.
        // -1 means the source element is not on this rank.
        std::vector<int> src_elem_to_local(cfg.n_src_cell, -1);
        for (int si = 0; si < cfg.n_src_cell; ++si) {
            for (int e = 0; e < n_local_cell; ++e) {
                if (part.local_cell_ids[e] == cfg.src_cell_ids[si]) {
                    src_elem_to_local[si] = e;
                    break;
                }
            }
        }
        if (cfg.n_src_cell > 0) {
            SEM_FORWARD_DEBUG_LOG(logger, "  source elements: " + std::to_string(cfg.n_src_cell));
        }

#ifdef SEM_WITH_CUDA
        // === Allocate GPU state (single-GPU native path) ===
        {
            gpu_state = cuda_allocate_state(n_local_cell, ngll, part.mass, part.pml_damping,
                                            part.dxi_dx, part.jacobian, part.lambda_, part.mu_,
                                            derivative_matrix.data(), gll_wts.data(), cfg,
                                            n_local_cell_dof, part.local_cell2rank_node,
                                            part.n_rank_node, rank_node_mass, rank_node_damping);
            // Copy source element offsets to device
            std::vector<int> src_offsets(cfg.n_src_cell, -1);
            for (int si = 0; si < cfg.n_src_cell; ++si) {
                src_offsets[si] = src_elem_to_local[si];
            }
            if (cfg.n_src_cell > 0)
                SEM_CUDA_CHECK(cudaMemcpy(gpu_state.d_src_elem_offsets, src_offsets.data(),
                                          cfg.n_src_cell * sizeof(int), cudaMemcpyHostToDevice));
        }
#endif

        struct ElementFieldBuffers {
            std::vector<sem::Real> strain;
            std::vector<sem::Real> stress;
            std::vector<sem::Real> rotation;
            std::vector<sem::Real> divergence;
            std::vector<sem::Real> pressure;
        };

        // Shared helper: compute enabled element-local derivative/constitutive fields
        // ONLY on output_cell_local cells.
        auto compute_subset_element_fields =
            [&](const sem::Real* subset_disp) -> ElementFieldBuffers {
            ElementFieldBuffers result;
            const size_t n_output_cell = output_cell_local.size();
            const size_t total_nodes = n_output_cell * static_cast<size_t>(n_node);
            if (wf_cfg.fields.strain)
                result.strain.assign(total_nodes * 6, 0.0);
            if (wf_cfg.fields.stress)
                result.stress.assign(total_nodes * 6, 0.0);
            if (wf_cfg.fields.rotation)
                result.rotation.assign(total_nodes * 3, 0.0);
            if (wf_cfg.fields.divergence)
                result.divergence.assign(total_nodes, 0.0);
            if (wf_cfg.fields.pressure)
                result.pressure.assign(total_nodes, 0.0);

            for (size_t out_idx = 0; out_idx < n_output_cell; ++out_idx) {
                const int elem = output_cell_local[out_idx];
                const size_t elem_node_base = static_cast<size_t>(elem) * n_node;
                const bool is_pml_cell = !part.pml_region.empty() &&
                                         static_cast<size_t>(elem) < part.pml_region.size() &&
                                         part.pml_region[elem] != 0;
                const sem::Real* disp_ptr = &subset_disp[out_idx * n_node * 3];
                for (int i = 0; i < ngll; ++i) {
                    for (int j = 0; j < ngll; ++j) {
                        for (int k = 0; k < ngll; ++k) {
                            const int node_idx = (i * ngll + j) * ngll + k;
                            const size_t global_node =
                                elem_node_base + static_cast<size_t>(node_idx);
                            const sem::Real* dxi_dx_ptr = &part.dxi_dx[global_node * 9];
                            sem::Real dudxi[3] = {0.0, 0.0, 0.0};
                            sem::Real dudeta[3] = {0.0, 0.0, 0.0};
                            sem::Real dudzeta[3] = {0.0, 0.0, 0.0};
                            for (int s = 0; s < ngll; ++s) {
                                sem::Real Di_s = derivative_matrix[i * ngll + s];
                                sem::Real Dj_s = derivative_matrix[j * ngll + s];
                                sem::Real Dk_s = derivative_matrix[k * ngll + s];
                                int node_sjk = (s * ngll + j) * ngll + k;
                                int node_isk = (i * ngll + s) * ngll + k;
                                int node_ijs = (i * ngll + j) * ngll + s;
                                for (int d = 0; d < 3; ++d) {
                                    const sem::Real ptr_center =
                                        sem::single_precision ? disp_ptr[3 * node_idx + d] : 0;
                                    dudxi[d] += Di_s * (disp_ptr[3 * node_sjk + d] - ptr_center);
                                    dudeta[d] += Dj_s * (disp_ptr[3 * node_isk + d] - ptr_center);
                                    dudzeta[d] += Dk_s * (disp_ptr[3 * node_ijs + d] - ptr_center);
                                }
                            }
                            sem::Real displacement_gradient[3][3];
                            for (int component = 0; component < 3; ++component) {
                                displacement_gradient[component][0] =
                                    dudxi[component] * dxi_dx_ptr[0] +
                                    dudeta[component] * dxi_dx_ptr[1] +
                                    dudzeta[component] * dxi_dx_ptr[2];
                                displacement_gradient[component][1] =
                                    dudxi[component] * dxi_dx_ptr[3] +
                                    dudeta[component] * dxi_dx_ptr[4] +
                                    dudzeta[component] * dxi_dx_ptr[5];
                                displacement_gradient[component][2] =
                                    dudxi[component] * dxi_dx_ptr[6] +
                                    dudeta[component] * dxi_dx_ptr[7] +
                                    dudzeta[component] * dxi_dx_ptr[8];
                            }

                            const size_t flat_node =
                                out_idx * n_node + static_cast<size_t>(node_idx);
                            const sem::Real divergence = displacement_gradient[0][0] +
                                                         displacement_gradient[1][1] +
                                                         displacement_gradient[2][2];
                            const sem::Real strain_voigt[6] = {
                                displacement_gradient[0][0],
                                displacement_gradient[1][1],
                                displacement_gradient[2][2],
                                static_cast<sem::Real>(0.5) *
                                    (displacement_gradient[0][1] + displacement_gradient[1][0]),
                                static_cast<sem::Real>(0.5) *
                                    (displacement_gradient[0][2] + displacement_gradient[2][0]),
                                static_cast<sem::Real>(0.5) *
                                    (displacement_gradient[1][2] + displacement_gradient[2][1]),
                            };

                            if (wf_cfg.fields.strain) {
                                const size_t offset = flat_node * 6;
                                for (int comp = 0; comp < 6; ++comp)
                                    result.strain[offset + comp] = strain_voigt[comp];
                            }
                            if (wf_cfg.fields.rotation) {
                                const size_t offset = flat_node * 3;
                                result.rotation[offset + 0] =
                                    static_cast<sem::Real>(0.5) *
                                    (displacement_gradient[2][1] - displacement_gradient[1][2]);
                                result.rotation[offset + 1] =
                                    static_cast<sem::Real>(0.5) *
                                    (displacement_gradient[0][2] - displacement_gradient[2][0]);
                                result.rotation[offset + 2] =
                                    static_cast<sem::Real>(0.5) *
                                    (displacement_gradient[1][0] - displacement_gradient[0][1]);
                            }
                            if (wf_cfg.fields.divergence) {
                                result.divergence[flat_node] = divergence;
                            }
                            if (wf_cfg.fields.needs_constitutive()) {
                                const sem::Real lambda_val = part.lambda_[global_node];
                                const sem::Real mu_val = part.mu_[global_node];
                                sem::Real stress_voigt[6] = {
                                    lambda_val * divergence +
                                        static_cast<sem::Real>(2.0) * mu_val * strain_voigt[0],
                                    lambda_val * divergence +
                                        static_cast<sem::Real>(2.0) * mu_val * strain_voigt[1],
                                    lambda_val * divergence +
                                        static_cast<sem::Real>(2.0) * mu_val * strain_voigt[2],
                                    static_cast<sem::Real>(2.0) * mu_val * strain_voigt[3],
                                    static_cast<sem::Real>(2.0) * mu_val * strain_voigt[4],
                                    static_cast<sem::Real>(2.0) * mu_val * strain_voigt[5],
                                };
                                if (part.has_attenuation && !part.rmemory_sls.empty() &&
                                    !is_pml_cell) {
                                    sem::Real memory_sum[SLS::VOIGT_COMPONENTS] = {};
                                    for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
                                        for (int comp = 0; comp < SLS::VOIGT_COMPONENTS; ++comp) {
                                            memory_sum[comp] +=
                                                part.rmemory_sls[SLS::sls_memory_offset(
                                                    global_node, mechanism, comp)];
                                        }
                                    }
                                    stress_voigt[0] -=
                                        memory_sum[SLS::DEVIATORIC_XX] + memory_sum[SLS::TRACE];
                                    stress_voigt[1] -=
                                        memory_sum[SLS::DEVIATORIC_YY] + memory_sum[SLS::TRACE];
                                    stress_voigt[2] += memory_sum[SLS::DEVIATORIC_XX] +
                                                       memory_sum[SLS::DEVIATORIC_YY] -
                                                       memory_sum[SLS::TRACE];
                                    stress_voigt[3] -= memory_sum[SLS::XY];
                                    stress_voigt[4] -= memory_sum[SLS::XZ];
                                    stress_voigt[5] -= memory_sum[SLS::YZ];
                                }
                                if (wf_cfg.fields.stress) {
                                    const size_t offset = flat_node * 6;
                                    for (int comp = 0; comp < 6; ++comp)
                                        result.stress[offset + comp] = stress_voigt[comp];
                                }
                                if (wf_cfg.fields.pressure) {
                                    result.pressure[flat_node] =
                                        -(stress_voigt[0] + stress_voigt[1] + stress_voigt[2]) /
                                        static_cast<sem::Real>(3.0);
                                }
                            }
                        }
                    }
                }
            }
            return result;
        };

        // === Newmark parameters ===
        sem::Real beta = 0.0;  // explicit central difference
        sem::Real gamma = 0.5;
        if (periodic) {
            if (!use_global_dof || part.has_cpml || part.has_attenuation ||
                part.coords.size() != static_cast<size_t>(n_local_cell_dof) ||
                part.vp.size() != part.local_cell2rank_node.size() ||
                part.vs.size() != part.vp.size() ||
                std::any_of(part.pml_damping.begin(), part.pml_damping.end(),
                            [](sem::Real damping) { return damping != 0; }))
                throw std::runtime_error("Incompatible periodic partition");

            const sem::Real wavenumber =
                2 * std::acos(-1.0) * cfg.periodic_mode / cfg.periodic_length_m;
            const sem::Real speed =
                cfg.periodic_component == 0 ? part.vp.front() : part.vs.front();
            const sem::Real frequency_rad_s = speed * std::abs(wavenumber);
            for (size_t node = 0; node < part.local_cell2rank_node.size(); ++node) {
                const auto index = 3 * part.local_cell2rank_node[node] + cfg.periodic_component;
                const sem::Real phase =
                    wavenumber * std::fmod(part.coords[3 * node], cfg.periodic_length_m);
                displacement.at(index) = cfg.periodic_amplitude_m * std::cos(phase);
                velocity.at(index) = cfg.periodic_amplitude_m * frequency_rad_s * std::sin(phase);
            }
        }

        // === Timing ===
        auto t_start = std::chrono::steady_clock::now();

        int n_snapshots = 0;
        if (record_writer && wf_cfg.stride > 0) {
            n_snapshots = (cfg.nsteps - 1) / wf_cfg.stride + (options.initialize ? 0 : 1);
        }
        logger.info(
            "  snapshots: " + std::to_string(n_snapshots) +
            " (stride=" + std::to_string(cfg.snapshot_stride) + ")" + "  total sim time: " +
            std::to_string((cfg.nsteps - int(periodic || options.initialize)) * cfg.solver_dt) +
            " s");

        // === Initialize restart writer ===
        int restart_stride = 0;
        if (cfg.restart_dt_s > 0.0 && cfg.solver_dt > 0.0) {
            restart_stride = static_cast<int>(std::round(cfg.restart_dt_s / cfg.solver_dt));
            if (restart_stride < 1)
                restart_stride = 1;
        } else if (cfg.restart_stride > 0) {
            restart_stride = cfg.restart_stride;
        }
        bool do_restart = (restart_stride > 0);
        if (do_restart) {
            logger.info("  restart stride: " + std::to_string(restart_stride));
        } else {
            SEM_FORWARD_DEBUG_LOG(logger, "  restart: disabled");
        }

        // === Main time loop ===
        int start_step = 0;
        if (options.initialize) {
            options.initialize(displacement, velocity, acceleration, part.rmemory_sls,
                               part.strain_old);
            start_step = 1;
        } else if (resume_mode) {
            try {
                RestartState rs = read_restart(output_dir, rank);
                if (!rs.displacement.empty() && rs.step > 0 && rs.step < cfg.nsteps) {
                    if (part.has_cpml != rs.has_cpml) {
                        throw std::runtime_error(
                            "restart C-PML state does not match the current model");
                    }
                    if (part.has_cpml) {
                        if (rs.pml_displ_old.size() != part.pml_displ_old.size() ||
                            rs.pml_displ_new.size() != part.pml_displ_new.size() ||
                            rs.rmemory_displ.size() != part.rmemory_displ.size() ||
                            rs.rmemory_strain.size() != part.rmemory_strain.size()) {
                            throw std::runtime_error("restart C-PML state has incompatible sizes");
                        }
                    }
                    if (part.has_attenuation != rs.has_attenuation) {
                        throw std::runtime_error(
                            "restart attenuation state does not match the current model");
                    }
                    if (part.has_attenuation) {
                        if (rs.rmemory_sls.size() != part.rmemory_sls.size() ||
                            rs.sls_strain_old.size() != part.strain_old.size()) {
                            throw std::runtime_error("restart SLS state has incompatible sizes");
                        }
                    }

                    displacement = std::move(rs.displacement);
                    velocity = std::move(rs.velocity);
                    acceleration = std::move(rs.acceleration);
                    if (!rs.pml_damping.empty()) {
                        if (use_global_dof) {
                            if (rs.pml_damping.size() != rank_node_damping.size()) {
                                throw std::runtime_error(
                                    "restart pml_damping has incompatible size");
                            }
                            rank_node_damping = std::move(rs.pml_damping);
                        } else {
                            part.pml_damping = std::move(rs.pml_damping);
                        }
                    }
                    if (part.has_cpml) {
                        part.pml_displ_old = std::move(rs.pml_displ_old);
                        part.pml_displ_new = std::move(rs.pml_displ_new);
                        part.rmemory_displ = std::move(rs.rmemory_displ);
                        part.rmemory_strain = std::move(rs.rmemory_strain);
                    }
                    if (part.has_attenuation) {
                        part.rmemory_sls = std::move(rs.rmemory_sls);
                        part.strain_old = std::move(rs.sls_strain_old);
                    }
                    start_step = rs.step + 1;
                    if (station_recorder) {
                        station_recorder->load_for_resume(rs.step);
                    }
                    logger.info("  resumed at step " + std::to_string(start_step) +
                                " (time_s=" + std::to_string(rs.time_s) + ")");
                }
            } catch (const std::exception& ex) {
                logger.error(std::string("  resume failed: ") + ex.what() +
                             " — starting from scratch");
            }
        }
        // Zero initial motion plus zero assembled force preserves the fixed wall.
        zero_wall_field(part, displacement);
        zero_wall_field(part, velocity);
        zero_wall_field(part, acceleration);
        if (start_step > 0)
            reset_wall_memory(part);
        std::unique_ptr<RestartWriter> restart_writer;
        if (do_restart) {
            restart_writer = std::make_unique<RestartWriter>(output_dir, rank, n_local_cell, ngll,
                                                             use_global_dof, part.n_rank_node);
        }
#ifdef SEM_WITH_CUDA
        cuda_upload_cpml_data(gpu_state, part, n_node);
        cuda_upload_sls_data(gpu_state, part, n_node);
        if (station_recorder) {
            cuda_upload_station_data(gpu_state, *station_recorder);
        }
        if (start_step > 0 || periodic) {
            cuda_copy_state_from_host(gpu_state, displacement, velocity, acceleration);
            if (start_step > 0 && !part.has_cpml) {
                cuda_copy_damping_from_host(gpu_state,
                                            use_global_dof ? rank_node_damping : part.pml_damping);
            }
        }
        SEM_CUDA_PROFILE_CREATE(cuda_step_profile, profile);
#endif
        SEM_PROFILE_ACCUMULATE(profile.setup_s, setup_start);
        for (int step = start_step; step < cfg.nsteps; ++step) {
            const bool write_snapshot =
                record_writer && wf_cfg.stride > 0 && step % wf_cfg.stride == 0;
            const bool observe_final = options.observe_final && step == cfg.nsteps - 1;
            auto consume_fields = [&](const WavefieldStepData& fields, double time_s) {
                if (write_snapshot)
                    record_writer->write_step(step, time_s, fields);
                if (observe_final)
                    options.observe_final(fields, output_node_rank.size(),
                                          output_cell_local.size() * n_node);
            };
            // A zero-length Newmark step assembles acceleration from the initial field.
            const sem::Real solver_dt = periodic && step == 0 ? 0.0 : cfg.solver_dt;
#ifdef SEM_WITH_CUDA
            // === GPU-native path (single-GPU, no MPI) ===
            // All state vectors live on device. Only copy for I/O.
            if (gpu_state.use_global_dof) {
                // ---- CG-SEM global assembly on GPU ----
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 0);
                cuda_newmark_predict(gpu_state, solver_dt, beta);
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 1);

                // Sync predicted displacement at shared interface nodes (multi-rank).
                // Mirrors CPU CG-SEM step 2: exchange u_tilde, average by share count.
                // No-op for single-GPU (exchange_patterns empty; exchange_halo is no-op
                // under SEM_NO_MPI).
                if (!exchange_patterns.empty()) {
                    SEM_PROFILE_START(stage_start);
                    cuda_copy_predicted_displacement_to_host(gpu_state, displacement_tilde.data());
                    std::vector<sem::Real> predicted_displacement_avg(displacement_tilde);
                    exchange_halo(exchange_patterns, predicted_displacement_avg, 3);
                    for (const auto& pat : exchange_patterns) {
                        for (int dof_idx : pat.recv_dof_indices) {
                            int node_id = dof_idx / 3;
                            displacement_tilde[dof_idx] =
                                predicted_displacement_avg[dof_idx] / node_share_count[node_id];
                        }
                    }
                    cuda_copy_predicted_displacement_from_host(gpu_state,
                                                               displacement_tilde.data());
                    SEM_PROFILE_ACCUMULATE(profile.displacement_exchange_s, stage_start);
                }
                cuda_zero_wall(gpu_state, gpu_state.d_rank_node_displacement_tilde);
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 2);

                if (part.has_cpml) {
                    cuda_cpml_update_displ_fields(gpu_state, solver_dt, n_node);
                }
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 3);
                if (part.has_cpml) {
                    cuda_cpml_update_displ_memory(gpu_state, n_node);
                }
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 4);
                if (part.has_cpml) {
                    cuda_cpml_update_strain_memory(gpu_state, ngll, n_node);
                }
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 5);

                // Gather predicted displacement → element-local for kernel
                cuda_gather_predicted(gpu_state);
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 6);

                cuda_launch_element_residual(gpu_state, ngll, n_local_cell);
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 7);
                if (part.has_cpml) {
                    cuda_cpml_accel_contribution(gpu_state, solver_dt, ngll, n_node);
                } else {
                    cuda_pml_damping(gpu_state);
                }
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 8);
                {
                    sem::Real stf_val = 0.0;
                    if (step < static_cast<int>(cfg.stf_t.size())) {
                        stf_val = cfg.stf_values[step];
                    }
                    if (stf_val != 0.0) {
                        cuda_source_injection(gpu_state, stf_val * cfg.source_force_vector[0],
                                              stf_val * cfg.source_force_vector[1],
                                              stf_val * cfg.source_force_vector[2],
                                              cfg.n_src_cell);
                    }
                }
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 9);
                // Scatter element-local → global (atomicAdd at shared nodes)
                cuda_scatter_to_rank(gpu_state);
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 10);

                // MPI halo exchange on global residual (multi-rank CG-SEM).
                // Mirrors CPU CG-SEM step 6: accumulate neighbor contributions at
                // shared nodes. No-op for single-GPU (exchange_patterns empty).
                if (!exchange_patterns.empty()) {
                    SEM_PROFILE_START(stage_start);
                    cuda_copy_residual_to_host(gpu_state, residual.data());
                    exchange_halo(exchange_patterns, residual, 3);
                    cuda_copy_residual_from_host(gpu_state, residual.data());
                    SEM_PROFILE_ACCUMULATE(profile.residual_exchange_s, stage_start);
                }
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 11);
                cuda_zero_wall(gpu_state, gpu_state.d_rank_node_residual);
                cuda_newmark_correct(gpu_state, solver_dt, beta, gamma);
                SEM_CUDA_PROFILE_RECORD(cuda_step_profile, 12);
                SEM_CUDA_PROFILE_ACCUMULATE(cuda_step_profile, profile, !exchange_patterns.empty(),
                                            !exchange_patterns.empty());
            }

            // 1. Sample stations BEFORE restart checkpoint so shard stays aligned with restart.
            const double step_time_s =
                static_cast<double>(step) * static_cast<double>(cfg.solver_dt);
            if (station_recorder && st_cfg.stride > 0 && step % st_cfg.stride == 0) {
                StationSampleBatch batch;
                cuda_sample_stations(gpu_state, st_cfg.fields, batch);
                station_recorder->append_sample(step, step_time_s, batch);
            }

            // 2. Write restart (every restart_stride solver steps)
            bool sls_copied_this_step = false;
            if (do_restart && step > 0 && step % restart_stride == 0) {
                SEM_PROFILE_START(stage_start);
                cuda_copy_state_to_host(gpu_state, displacement, velocity, acceleration);
                cuda_copy_cpml_to_host(gpu_state, part);
                cuda_copy_sls_to_host(gpu_state, part);
                sls_copied_this_step = true;
                restart_writer->write(step, step_time_s, displacement, velocity, acceleration,
                                      use_global_dof ? rank_node_damping : part.pml_damping,
                                      &part);
                if (station_recorder) {
                    station_recorder->flush_shard();
                }
                SEM_PROFILE_ACCUMULATE(profile.restart_io_s, stage_start);
            }

            // 3. Write wavefield snapshot: deduplicated nodal fields + element-local fields
            if ((write_snapshot || observe_final) && !output_cell_local.empty()) {
                SEM_PROFILE_START(stage_start);
                const bool need_element_fields = wf_cfg.fields.any_element_local();
                const bool need_disp = wf_cfg.fields.displacement || need_element_fields;
                if (need_disp)
                    cuda_copy_displacement_to_host(gpu_state, displacement);
                if (wf_cfg.fields.velocity)
                    cuda_copy_velocity_to_host(gpu_state, velocity);
                if (wf_cfg.fields.acceleration)
                    cuda_copy_acceleration_to_host(gpu_state, acceleration);
                if (wf_cfg.fields.needs_constitutive() && part.has_attenuation &&
                    !sls_copied_this_step) {
                    cuda_copy_sls_memory_to_host(gpu_state, part);
                }
                SEM_PROFILE_ACCUMULATE(profile.snapshot_state_copy_s, stage_start);

                SEM_PROFILE_RESTART(stage_start);
                WavefieldStepData step_data;
                if (wf_cfg.fields.displacement) {
                    if (output_nodes_are_identity) {
                        step_data.displacement = displacement.data();
                    } else {
                        extract_nodes_from_rank(displacement, output_node_rank,
                                                wavefield_displacement);
                        step_data.displacement = wavefield_displacement.data();
                    }
                }
                if (wf_cfg.fields.velocity) {
                    if (output_nodes_are_identity) {
                        step_data.velocity = velocity.data();
                    } else {
                        extract_nodes_from_rank(velocity, output_node_rank, wavefield_velocity);
                        step_data.velocity = wavefield_velocity.data();
                    }
                }
                if (wf_cfg.fields.acceleration) {
                    if (output_nodes_are_identity) {
                        step_data.acceleration = acceleration.data();
                    } else {
                        extract_nodes_from_rank(acceleration, output_node_rank,
                                                wavefield_acceleration);
                        step_data.acceleration = wavefield_acceleration.data();
                    }
                }
                if (need_element_fields) {
                    gather_cells_from_rank(displacement, part.local_cell2rank_node,
                                           output_cell_local, n_node, wavefield_cell_displacement);
                }
                SEM_PROFILE_ACCUMULATE(profile.snapshot_gather_s, stage_start);

                ElementFieldBuffers elem_fields;
                if (need_element_fields) {
                    SEM_PROFILE_RESTART(stage_start);
                    elem_fields =
                        compute_subset_element_fields(wavefield_cell_displacement.data());
                    step_data.strain = wf_cfg.fields.strain ? elem_fields.strain.data() : nullptr;
                    step_data.stress = wf_cfg.fields.stress ? elem_fields.stress.data() : nullptr;
                    step_data.rotation =
                        wf_cfg.fields.rotation ? elem_fields.rotation.data() : nullptr;
                    step_data.divergence =
                        wf_cfg.fields.divergence ? elem_fields.divergence.data() : nullptr;
                    step_data.pressure =
                        wf_cfg.fields.pressure ? elem_fields.pressure.data() : nullptr;
                    SEM_PROFILE_ACCUMULATE(profile.snapshot_strain_s, stage_start);
                }

                SEM_PROFILE_START(write_start);
                consume_fields(step_data, step_time_s);
                SEM_PROFILE_ACCUMULATE(profile.snapshot_write_s, write_start);
            }
#else
            // --- CPU path ---
            if (use_global_dof) {
                // === CG-SEM global assembly path ===

                // 0. C-PML: Save PML_displ_old BEFORE predictor (uses old fields)
                //    Matches SPECFEM3D update_displ_elastic_PML called before predictor
                if (part.has_cpml) {
                    SEM_PROFILE_START(stage_start);
                    cpml_save_displ_old(part, displacement, velocity, acceleration, solver_dt,
                                        n_node);
                    SEM_PROFILE_ACCUMULATE(profile.cpml_displacement_state_s, stage_start);
                }

                // 1. Newmark predictor (global arrays)
                SEM_PROFILE_START(stage_start);
                newmark_predict(solver_dt, beta, displacement, velocity, acceleration,
                                displacement_tilde);
                SEM_PROFILE_ACCUMULATE(profile.newmark_predict_s, stage_start);

                // 2. Sync predicted displacement at shared interface nodes.
                //    Each rank's predictor uses its own (u,v,a) which may differ
                //    at shared nodes. Averaging u_tilde before the element kernel
                //    ensures all sharing ranks use the same displacement ->
                //    consistent residual -> correct assembled acceleration.
                //    The divisor is node_share_count (1 + n_neighbors), not a
                //    hardcoded 0.5, so nodes shared by 3+ ranks are averaged
                //    correctly.
                if (!exchange_patterns.empty()) {
                    SEM_PROFILE_RESTART(stage_start);
                    std::vector<sem::Real> predicted_displacement_avg(displacement_tilde);
                    exchange_halo(exchange_patterns, predicted_displacement_avg, 3);
                    for (const auto& pat : exchange_patterns) {
                        for (int dof_idx : pat.recv_dof_indices) {
                            int node_id = dof_idx / 3;
                            displacement_tilde[dof_idx] =
                                predicted_displacement_avg[dof_idx] / node_share_count[node_id];
                        }
                    }
                    SEM_PROFILE_ACCUMULATE(profile.displacement_exchange_s, stage_start);
                }

                // 3. Gather predicted displacement → element-local for kernel
                SEM_PROFILE_RESTART(stage_start);
                zero_wall_field(part, displacement_tilde);
                gather_from_rank(displacement_tilde, part.local_cell2rank_node, n_local_cell,
                                 n_node, local_cell_displacement);
                SEM_PROFILE_ACCUMULATE(profile.gather_s, stage_start);

                // 3a. C-PML: Save PML_displ_new AFTER predictor (uses predicted fields)
                if (part.has_cpml) {
                    SEM_PROFILE_RESTART(stage_start);
                    cpml_save_displ_new(part, displacement_tilde, velocity, acceleration,
                                        solver_dt, n_node);
                    SEM_PROFILE_ACCUMULATE(profile.cpml_displacement_state_s, stage_start);
                }

                // 3b. C-PML: Update memory variables BEFORE kernel (matches SPECFEM3D
                //     where rmemory update is inside pml_compute_accel_contribution,
                //     before the accel contribution is computed)
                if (part.has_cpml) {
                    SEM_PROFILE_RESTART(stage_start);
                    cpml_update_displ_memory(part, n_node);
                    SEM_PROFILE_ACCUMULATE(profile.cpml_displacement_memory_s, stage_start);
                    SEM_PROFILE_RESTART(stage_start);
                    cpml_update_strain_memory(part, derivative_matrix.data(), gll_wts.data(),
                                              ngll);
                    SEM_PROFILE_ACCUMULATE(profile.cpml_strain_memory_s, stage_start);
                }

                // 3. Zero element-local residual, compute element kernel
                SEM_PROFILE_RESTART(stage_start);
                std::fill(local_cell_residual.begin(), local_cell_residual.end(), 0.0);
                compute_element_residual(
                    n_local_cell, part.dxi_dx.data(), part.jacobian.data(), part.lambda_.data(),
                    part.mu_.data(), derivative_matrix.data(), gll_wts.data(), ngll,
                    local_cell_displacement.data(), local_cell_residual.data(),
                    part.pml_region.empty() ? nullptr : part.pml_region.data(),
                    part.pml_coef_strain.empty() ? nullptr : part.pml_coef_strain.data(),
                    part.rmemory_strain.empty() ? nullptr : part.rmemory_strain.data(),
                    part.has_attenuation ? part.rmemory_sls.data() : nullptr,
                    part.has_attenuation ? part.strain_old.data() : nullptr,
                    part.has_attenuation ? part.sls_decay.data() : nullptr,
                    part.has_attenuation ? part.sls_forcing_mu.data() : nullptr,
                    part.has_attenuation ? part.sls_forcing_kappa.data() : nullptr,
                    part.has_attenuation);
                SEM_PROFILE_ACCUMULATE(profile.element_residual_s, stage_start);

                // 4. PML damping / C-PML accel contribution
                SEM_PROFILE_RESTART(stage_start);
                if (part.has_cpml) {
                    // C-PML: Add acceleration correction to element-local residual
                    // Uses PREDICTED displacement (displacement_tilde) and velocity
                    cpml_accel_contribution(part, displacement_tilde, velocity, acceleration,
                                            solver_dt, part.local_cell2rank_node, gll_wts,
                                            local_cell_residual, n_local_cell, n_node);
                } else {
                    // Legacy: linear-ramp velocity damping (backward compat)
                    for (int node_id = 0; node_id < part.n_rank_node; ++node_id) {
                        sem::Real d = rank_node_damping[node_id];
                        if (d > 0.0) {
                            int base = node_id * 3;
                            velocity[base + 0] -= d * velocity[base + 0];
                            velocity[base + 1] -= d * velocity[base + 1];
                            velocity[base + 2] -= d * velocity[base + 2];
                        }
                    }
                }
                SEM_PROFILE_ACCUMULATE(profile.cpml_acceleration_s, stage_start);

                // 5. Source injection into element-local residual
                SEM_PROFILE_RESTART(stage_start);
                {
                    sem::Real stf_val = 0.0;
                    if (step < static_cast<int>(cfg.stf_t.size())) {
                        stf_val = cfg.stf_values[step];
                    }
                    if (stf_val != 0.0) {
                        const sem::Real force_components[3] = {
                            stf_val * cfg.source_force_vector[0],
                            stf_val * cfg.source_force_vector[1],
                            stf_val * cfg.source_force_vector[2]};
                        for (int si = 0; si < cfg.n_src_cell; ++si) {
                            int elem_idx = src_elem_to_local[si];
                            if (elem_idx < 0)
                                continue;
                            int weight_off = si * n_node;
                            int dof_base_elem = elem_idx * n_node * 3;
                            for (int n = 0; n < n_node; ++n) {
                                sem::Real w = cfg.src_weights[weight_off + n];
                                if (w == 0.0)
                                    continue;
                                for (int d = 0; d < 3; ++d) {
                                    if (force_components[d] != 0.0) {
                                        local_cell_residual[dof_base_elem + n * 3 + d] +=
                                            force_components[d] * w;
                                    }
                                }
                            }
                        }
                    }
                }
                SEM_PROFILE_ACCUMULATE(profile.source_injection_s, stage_start);

                // 6. Scatter element-local → global (accumulates at shared nodes)
                SEM_PROFILE_RESTART(stage_start);
                scatter_to_rank(local_cell_residual, part.local_cell2rank_node, n_local_cell,
                                n_node, residual);
                SEM_PROFILE_ACCUMULATE(profile.scatter_s, stage_start);

                // 6. MPI halo exchange on global residual
                SEM_PROFILE_RESTART(stage_start);
                exchange_halo(exchange_patterns, residual, 3);
                SEM_PROFILE_ACCUMULATE(profile.residual_exchange_s, stage_start);

                // 7. Newmark corrector (global arrays, global mass)
                SEM_PROFILE_RESTART(stage_start);
                zero_wall_field(part, residual);
                newmark_correct(solver_dt, beta, gamma, rank_node_mass, displacement, velocity,
                                acceleration, residual);
                SEM_PROFILE_ACCUMULATE(profile.newmark_correct_s, stage_start);

                // 8. C-PML memory updates moved to step 3b (before kernel)
            }

            // 1. Sample stations BEFORE restart checkpoint so shard stays aligned with restart.
            const double step_time_s =
                static_cast<double>(step) * static_cast<double>(cfg.solver_dt);
            if (station_recorder && st_cfg.stride > 0 && step % st_cfg.stride == 0) {
                station_recorder->sample_cpu(step, step_time_s, part, displacement, velocity,
                                             acceleration);
            }

            // 2. Write restart (every restart_stride solver steps)
            if (do_restart && step > 0 && step % restart_stride == 0) {
                SEM_PROFILE_START(stage_start);
                restart_writer->write(step, step_time_s, displacement, velocity, acceleration,
                                      use_global_dof ? rank_node_damping : part.pml_damping,
                                      &part);
                if (station_recorder) {
                    station_recorder->flush_shard();
                }
                SEM_PROFILE_ACCUMULATE(profile.restart_io_s, stage_start);
            }

            // 3. Write wavefield snapshot: deduplicated nodal fields + element-local fields
            if ((write_snapshot || observe_final) && !output_cell_local.empty()) {
                SEM_PROFILE_START(stage_start);
                const bool need_element_fields = wf_cfg.fields.any_element_local();
                WavefieldStepData step_data;
                if (wf_cfg.fields.displacement) {
                    if (output_nodes_are_identity) {
                        step_data.displacement = displacement.data();
                    } else {
                        extract_nodes_from_rank(displacement, output_node_rank,
                                                wavefield_displacement);
                        step_data.displacement = wavefield_displacement.data();
                    }
                }
                if (wf_cfg.fields.velocity) {
                    if (output_nodes_are_identity) {
                        step_data.velocity = velocity.data();
                    } else {
                        extract_nodes_from_rank(velocity, output_node_rank, wavefield_velocity);
                        step_data.velocity = wavefield_velocity.data();
                    }
                }
                if (wf_cfg.fields.acceleration) {
                    if (output_nodes_are_identity) {
                        step_data.acceleration = acceleration.data();
                    } else {
                        extract_nodes_from_rank(acceleration, output_node_rank,
                                                wavefield_acceleration);
                        step_data.acceleration = wavefield_acceleration.data();
                    }
                }
                if (need_element_fields) {
                    gather_cells_from_rank(displacement, part.local_cell2rank_node,
                                           output_cell_local, n_node, wavefield_cell_displacement);
                }
                SEM_PROFILE_ACCUMULATE(profile.snapshot_gather_s, stage_start);

                ElementFieldBuffers elem_fields;
                if (need_element_fields) {
                    SEM_PROFILE_RESTART(stage_start);
                    elem_fields =
                        compute_subset_element_fields(wavefield_cell_displacement.data());
                    step_data.strain = wf_cfg.fields.strain ? elem_fields.strain.data() : nullptr;
                    step_data.stress = wf_cfg.fields.stress ? elem_fields.stress.data() : nullptr;
                    step_data.rotation =
                        wf_cfg.fields.rotation ? elem_fields.rotation.data() : nullptr;
                    step_data.divergence =
                        wf_cfg.fields.divergence ? elem_fields.divergence.data() : nullptr;
                    step_data.pressure =
                        wf_cfg.fields.pressure ? elem_fields.pressure.data() : nullptr;
                    SEM_PROFILE_ACCUMULATE(profile.snapshot_strain_s, stage_start);
                }

                SEM_PROFILE_START(write_start);
                consume_fields(step_data, step_time_s);
                SEM_PROFILE_ACCUMULATE(profile.snapshot_write_s, write_start);
            }
#endif

            // --- Progress report (every log_stride steps, plus last) ---
            if ((step + 1) % cfg.log_stride == 0 || step == cfg.nsteps - 1) {
                auto t_now = std::chrono::steady_clock::now();
                double elapsed = std::chrono::duration<double>(t_now - t_start).count();
                int pct = (step + 1) * 100 / cfg.nsteps;
                double eta =
                    (step + 1 < cfg.nsteps) ? elapsed * (cfg.nsteps - step - 1) / (step + 1) : 0.0;

                // Estimated finish time = now + eta
                auto finish_tp = std::chrono::system_clock::now() +
                                 std::chrono::duration_cast<std::chrono::system_clock::duration>(
                                     std::chrono::duration<double>(eta));
                auto finish_t = std::chrono::system_clock::to_time_t(finish_tp);
                char finish_buf[20];
                std::strftime(finish_buf, sizeof(finish_buf), "%Y-%m-%d %H:%M:%S",
                              std::localtime(&finish_t));

                std::ostringstream prog;
                prog << std::setw(7) << std::left
                     << (std::to_string(step + 1) + "/" + std::to_string(cfg.nsteps)) << " "
                     << std::setw(4) << pct << "%"
                     << " elapsed=" << std::fixed << std::setprecision(1) << std::setw(6)
                     << elapsed << "s  eta=" << std::setw(6) << eta << "s"
                     << "  finish~" << finish_buf;
                logger.progress(prog.str());
            }
        }

        logger.progress_done();

        SEM_PROFILE_START(close_start);
#ifdef SEM_WITH_CUDA
        cuda_free_state(gpu_state);
#endif

        // === Finalize ===
        if (station_recorder) {
            if (eff_nprocs == 1) {
                station_recorder->write_final_single_rank();
            }
#ifndef SEM_NO_MPI
            else {
                station_recorder->flush_shard();
                MPI_Barrier(MPI_COMM_WORLD);
                if (rank == 0) {
                    station_recorder->merge_shards_on_rank0();
                }
                MPI_Barrier(MPI_COMM_WORLD);
            }
#endif
        }
        if (record_writer) {
            record_writer->close();
        }
        if (restart_writer) {
            restart_writer->close();
        }
        SEM_PROFILE_ACCUMULATE(profile.output_close_s, close_start);

        auto t_end = std::chrono::steady_clock::now();
        double total_elapsed = std::chrono::duration<double>(t_end - t_start).count();
        logger.info("simulation complete, " + std::to_string(cfg.nsteps) + " steps in " +
                    std::to_string(total_elapsed) + "s");
        print_profile(logger, profile);
    } catch (const std::exception& ex) {
        logger.error(std::string("Error: ") + ex.what());
        return 1;
    }

    return 0;
}

int run_cli(int argc, char** argv, const char* solver_name) {
#ifndef SEM_NO_MPI
    MPI_Init(&argc, &argv);
#endif
    int rank = 0;
    int nprocs = 1;
#ifndef SEM_NO_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#endif

    int effective_nprocs_pass = 0;
#ifdef SEM_WITH_CUDA
    {
        int n_devices = 0;
        cudaError_t cerr = cudaGetDeviceCount(&n_devices);
        if (cerr != cudaSuccess)
            n_devices = 0;

        if (n_devices == 0) {
            if (rank == 0)
                std::cerr << "Error: no CUDA-capable GPU found.\n";
#ifndef SEM_NO_MPI
            MPI_Finalize();
#endif
            return 1;
        }

#ifndef SEM_NO_MPI
        MPI_Comm shm_comm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
        int shm_size = 0;
        int shm_rank = 0;
        MPI_Comm_size(shm_comm, &shm_size);
        MPI_Comm_rank(shm_comm, &shm_rank);
        MPI_Comm_free(&shm_comm);

        if (shm_size > n_devices) {
            if (shm_size < nprocs) {
                if (rank == 0) {
                    std::cerr << "Error: " << shm_size << " MPI ranks on this node exceed "
                              << n_devices << " local GPU(s) in a multi-node launch.\n";
                }
                MPI_Finalize();
                return 1;
            }
            if (n_devices > 1) {
                if (rank == 0) {
                    std::cerr << "Error: reducing " << nprocs << " MPI ranks to " << n_devices
                              << " GPUs (1 < effective_nprocs < n_ranks) is unsupported.\n";
                }
                MPI_Finalize();
                return 1;
            }
            // Single-node reduction to 1 GPU: excess ranks exit cleanly after warning.
            if (rank == 0) {
                std::cout << "[WARN] " << nprocs << " MPI ranks on this node but only "
                          << n_devices << " GPU(s) — reducing to 1 effective rank.\n";
            }
            if (shm_rank >= n_devices) {
                MPI_Finalize();
                return 0;
            }
            effective_nprocs_pass = 1;
        }
        cudaSetDevice(shm_rank % n_devices);
#else
        cudaSetDevice(rank % n_devices);
#endif
    }
#endif

    try {
        RunOptions options;
        options.effective_nprocs = effective_nprocs_pass;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--config" && i + 1 < argc) {
                options.config_path = argv[++i];
            } else if (arg == "--partitions-dir" && i + 1 < argc) {
                options.partitions_dir = argv[++i];
            } else if (arg == "--output-dir" && i + 1 < argc) {
                options.output_dir = argv[++i];
            } else if (arg == "--resume") {
                options.resume_mode = true;
            } else if (arg == "--direction") {
                if (rank == 0) {
                    std::cerr << "Error: --direction has been removed; configure "
                                 "source_force_vector in config.py / config.h5 instead.\n";
                }
#ifndef SEM_NO_MPI
                MPI_Finalize();
#endif
                return 1;
            } else if (arg == "--help" || arg == "-h") {
                if (rank == 0) {
                    std::cout << "Usage: " << argv[0]
                              << " [--config PATH] [--partitions-dir DIR] [--output-dir DIR]"
                                 " [--resume]\n"
                              << "  Defaults:\n"
                              << "    --config         config.h5\n"
                              << "    --partitions-dir partitions\n"
                              << "    --output-dir     output\n";
                }
#ifndef SEM_NO_MPI
                MPI_Finalize();
#endif
                return 0;
            } else {
                if (rank == 0) {
                    std::cerr << "Error: unknown or incomplete option: " << arg << "\n"
                              << "Usage: " << argv[0]
                              << " [--config PATH] [--partitions-dir DIR] [--output-dir DIR]"
                                 " [--resume]\n";
                }
#ifndef SEM_NO_MPI
                MPI_Finalize();
#endif
                return 1;
            }
        }

        if (rank == 0) {
            std::cout << solver_name << ": config=" << options.config_path
                      << " partitions=" << options.partitions_dir
                      << " output=" << options.output_dir;
            if (options.resume_mode)
                std::cout << " (resume mode)";
            std::cout << std::endl;
        }

        int result = run_forward(options);

#ifndef SEM_NO_MPI
        MPI_Finalize();
#endif
        return result;

    } catch (const std::exception& ex) {
        std::cerr << "[Rank " << rank << "] Fatal error: " << ex.what() << std::endl;
#ifndef SEM_NO_MPI
        MPI_Finalize();
#endif
        return 1;
    }
}

}  // namespace sem
