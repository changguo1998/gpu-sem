#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sem/types.hpp"

namespace sem {

/// Precomputed per-step station sample vectors (e.g. from GPU-native station kernels).
struct StationSampleBatch {
    std::vector<sem::Real> displacement;  // [n_local_cont * 3]
    std::vector<sem::Real> velocity;      // [n_local_cont * 3]
    std::vector<sem::Real> acceleration;  // [n_local_cont * 3]
    std::vector<sem::Real> strain;        // [n_local_strain * 6]
    std::vector<sem::Real> stress;        // [n_local_strain * 6]
    std::vector<sem::Real> rotation;      // [n_local_strain * 3]
    std::vector<sem::Real> divergence;    // [n_local_strain * 1]
    std::vector<sem::Real> pressure;      // [n_local_strain * 1]
};

/// MPI-free per-rank station recorder with atomic shard persistence,
/// resume truncation, and rank-0 merging into <output_dir>/stations.h5.
class StationRecorder {
public:
    StationRecorder(const std::string& output_dir, int rank, int effective_nprocs, int ngll,
                    double solver_dt, const StationOutputSettings& settings,
                    const std::vector<int64_t>& local_cell_ids);

    /// Sample enabled fields on CPU directly from global rank-node state vectors.
    void sample_cpu(int step, double time_s, const RankData& part,
                    const std::vector<sem::Real>& displacement,
                    const std::vector<sem::Real>& velocity,
                    const std::vector<sem::Real>& acceleration);

    /// Append one precomputed sample (e.g. from GPU-native station kernels).
    void append_sample(int step, double time_s, const StationSampleBatch& batch);

    /// Atomically flush this rank's samples to <output_dir>/.stations_rank_{rank}.h5.
    void flush_shard() const;

    /// Load prior samples for --resume, keeping strictly step <= restart_step.
    /// Reads .stations_rank_{rank}.h5 first if present, else falls back to stations.h5.
    void load_for_resume(int restart_step);

    /// Single-rank final atomic write directly to <output_dir>/stations.h5.
    void write_final_single_rank() const;

    /// Rank-0 merge of all .stations_rank_{0..effective_nprocs-1}.h5 into stations.h5.
    void merge_shards_on_rank0() const;

    int local_continuous_count() const { return static_cast<int>(local_station_indices_.size()); }
    int local_strain_count() const { return static_cast<int>(local_strain_entry_indices_.size()); }
    int n_node() const { return n_node_; }
    const std::vector<int32_t>& local_continuous_cells() const { return local_continuous_cells_; }
    const std::vector<sem::Real>& local_continuous_weights() const {
        return local_continuous_weights_;
    }
    const std::vector<int32_t>& local_strain_cells() const { return local_strain_cells_; }
    const std::vector<sem::Real>& local_strain_weights() const { return local_strain_weights_; }
    const std::vector<sem::Real>& local_strain_grad_weights() const {
        return local_strain_grad_weights_;
    }
    const StationOutputSettings& settings() const { return settings_; }
    const std::vector<int32_t>& steps() const { return steps_; }

private:
    std::string shard_path(int rank) const;
    std::string final_path() const;
    void write_final_file(
        const std::vector<int32_t>& all_steps, const std::vector<double>& all_times,
        const std::vector<double>& all_disp, const std::vector<double>& all_vel,
        const std::vector<double>& all_acc, const std::vector<double>& all_strain,
        const std::vector<double>& all_stress, const std::vector<double>& all_rotation,
        const std::vector<double>& all_divergence, const std::vector<double>& all_pressure) const;

    std::string output_dir_;
    int rank_;
    int effective_nprocs_;
    int ngll_;
    int n_node_;
    double solver_dt_;
    StationOutputSettings settings_;
    bool use_float32_;

    // Local ownership bindings (subset of global station/element-side entries)
    std::vector<int32_t> local_station_indices_;       // [n_local_cont]
    std::vector<int32_t> local_continuous_cells_;      // [n_local_cont] local cell idx
    std::vector<sem::Real> local_continuous_weights_;  // [n_local_cont * n_node]

    std::vector<int32_t> local_strain_entry_indices_;   // [n_local_strain]
    std::vector<int32_t> local_strain_cells_;           // [n_local_strain] local cell idx
    std::vector<sem::Real> local_strain_weights_;       // [n_local_strain * n_node]
    std::vector<sem::Real> local_strain_grad_weights_;  // [n_local_strain * n_node * 3]

    // Accumulated time-series buffers (stored in double to preserve full precision on merge)
    std::vector<int32_t> steps_;
    std::vector<double> times_s_;
    std::vector<double> disp_samples_;        // [n_samples * n_local_cont * 3]
    std::vector<double> vel_samples_;         // [n_samples * n_local_cont * 3]
    std::vector<double> acc_samples_;         // [n_samples * n_local_cont * 3]
    std::vector<double> strain_samples_;      // [n_samples * n_local_strain * 6]
    std::vector<double> stress_samples_;      // [n_samples * n_local_strain * 6]
    std::vector<double> rotation_samples_;    // [n_samples * n_local_strain * 3]
    std::vector<double> divergence_samples_;  // [n_samples * n_local_strain * 1]
    std::vector<double> pressure_samples_;    // [n_samples * n_local_strain * 1]
};

}  // namespace sem
