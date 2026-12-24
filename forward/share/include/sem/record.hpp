#pragma once

#include <hdf5.h>

#include <cstdint>
#include <string>
#include <vector>

#include "sem/types.hpp"

namespace sem {

/// Writes configurable element-local wavefield snapshots and the per-rank map.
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
                 const std::vector<int64_t>& output_cell_global_ids, int n_local_cell, int ngll,
                 const WavefieldOutputSettings& settings, int source_partition_start,
                 int source_partition_count);
    ~RecordWriter();

    /// Write the one-time per-rank cell map (wavefield_map_{rank}.h5).
    void write_map() const;

    /// Write one snapshot file (record_{rank}_{step}.h5) containing enabled fields.
    /// Arrays are compact over output_cell_local ([n_output_cell * n_node * ncomp]).
    void write_step(int step, double time_s, const sem::Real* displacement = nullptr,
                    const sem::Real* velocity = nullptr, const sem::Real* acceleration = nullptr,
                    const sem::Real* strain = nullptr);

    void close() {}

    int n_record_cell() const { return static_cast<int>(output_cell_local_.size()); }
    const std::vector<int32_t>& output_cell_local() const { return output_cell_local_; }
    const std::vector<int64_t>& output_cell_global_ids() const { return output_cell_global_ids_; }
    const WavefieldOutputSettings& settings() const { return settings_; }

    RecordWriter(const RecordWriter&) = delete;
    RecordWriter& operator=(const RecordWriter&) = delete;

private:
    std::string output_dir_;
    int rank_;
    std::vector<int32_t> output_cell_local_;
    std::vector<int64_t> output_cell_global_ids_;
    int n_local_cell_;
    int n_node_;
    WavefieldOutputSettings settings_;
    bool use_float32_;
    int source_partition_start_;
    int source_partition_count_;
    std::string cell_scope_;
    std::string fields_csv_;
};

}  // namespace sem
