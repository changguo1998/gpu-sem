#pragma once

#include <hdf5.h>

#include <cstdint>
#include <string>
#include <vector>

#include "sem/types.hpp"

namespace sem {

/// Non-owning pointers to enabled wavefield output buffers for one snapshot step.
///
/// Continuous nodal fields are deduplicated over output_node_rank:
///   - displacement / velocity / acceleration: [n_output_node * 3]
///
/// Element-local derivative and constitutive fields are stored per cell GLL node:
///   - strain / stress:       [n_output_cell * n_node * 6]
///   - rotation:              [n_output_cell * n_node * 3]
///   - divergence / pressure: [n_output_cell * n_node * 1]
struct WavefieldStepData {
    const sem::Real* displacement = nullptr;
    const sem::Real* velocity = nullptr;
    const sem::Real* acceleration = nullptr;
    const sem::Real* strain = nullptr;
    const sem::Real* stress = nullptr;
    const sem::Real* rotation = nullptr;
    const sem::Real* divergence = nullptr;
    const sem::Real* pressure = nullptr;
};

/// Writes configurable wavefield snapshots and the per-rank cell/node map.
///
/// Continuous fields match internal CG-SEM storage (deduplicated per-rank global
/// GLL nodes, 3D shape [1, n_output_node, 3]). Derivative/constitutive fields
/// preserve element-local discontinuities (4D shape [1, n_output_cell, n_node, ncomp]).
///
/// Output files live directly under output_dir:
///   - <output_dir>/wavefield_map_{rank}.h5
///   - <output_dir>/record_{rank}_{step}.h5
///
/// Both Debug and Release builds write strictly the fields enabled in
/// WavefieldOutputSettings (no #ifdef DEBUG schema divergence).
class RecordWriter {
public:
    RecordWriter(const std::string& output_dir, int rank,
                 const std::vector<int32_t>& output_cell_local,
                 const std::vector<int64_t>& output_cell_global_ids,
                 const std::vector<int32_t>& output_node_rank,
                 const std::vector<int64_t>& output_node_global_ids,
                 const std::vector<int32_t>& output_cell2output_node, int n_local_cell,
                 int n_rank_node, int ngll, const WavefieldOutputSettings& settings,
                 int source_partition_start, int source_partition_count);
    ~RecordWriter();

    /// Write the one-time per-rank cell and deduplicated-node map (wavefield_map_{rank}.h5).
    void write_map() const;

    /// Write one snapshot file (record_{rank}_{step}.h5) containing enabled fields.
    void write_step(int step, double time_s, const WavefieldStepData& data);

    void close() {}

    int n_record_cell() const { return static_cast<int>(output_cell_local_.size()); }
    int n_record_node() const { return static_cast<int>(output_node_rank_.size()); }
    const std::vector<int32_t>& output_cell_local() const { return output_cell_local_; }
    const std::vector<int64_t>& output_cell_global_ids() const { return output_cell_global_ids_; }
    const std::vector<int32_t>& output_node_rank() const { return output_node_rank_; }
    const std::vector<int64_t>& output_node_global_ids() const { return output_node_global_ids_; }
    const std::vector<int32_t>& output_cell2output_node() const {
        return output_cell2output_node_;
    }
    const WavefieldOutputSettings& settings() const { return settings_; }

    RecordWriter(const RecordWriter&) = delete;
    RecordWriter& operator=(const RecordWriter&) = delete;

private:
    std::string output_dir_;
    int rank_;
    std::vector<int32_t> output_cell_local_;
    std::vector<int64_t> output_cell_global_ids_;
    std::vector<int32_t> output_node_rank_;
    std::vector<int64_t> output_node_global_ids_;
    std::vector<int32_t> output_cell2output_node_;
    int n_local_cell_;
    int n_rank_node_;
    int n_node_;
    WavefieldOutputSettings settings_;
    bool use_float32_;
    int source_partition_start_;
    int source_partition_count_;
    std::string cell_scope_;
    std::string fields_csv_;
};

}  // namespace sem
