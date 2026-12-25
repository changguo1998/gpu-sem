// forward/share/src/assembly.cpp
#include "sem/assembly.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace sem {

void scatter_to_rank(const std::vector<sem::Real>& local_cell_residual,
                     const std::vector<int32_t>& local_cell2rank_node, int n_local_cell,
                     int n_node, std::vector<sem::Real>& rank_node_residual) {
    // Zero global residual before accumulation
    std::fill(rank_node_residual.begin(), rank_node_residual.end(), 0.0);

    for (int e = 0; e < n_local_cell; ++e) {
        for (int n = 0; n < n_node; ++n) {
            int node_id = local_cell2rank_node[e * n_node + n];
            int elem_base = (e * n_node + n) * 3;
            int glob_base = node_id * 3;
            for (int d = 0; d < 3; ++d) {
                rank_node_residual[glob_base + d] += local_cell_residual[elem_base + d];
            }
        }
    }
}

void gather_from_rank(const std::vector<sem::Real>& rank_node_field,
                      const std::vector<int32_t>& local_cell2rank_node, int n_local_cell,
                      int n_node, std::vector<sem::Real>& local_cell_field) {
    for (int e = 0; e < n_local_cell; ++e) {
        for (int n = 0; n < n_node; ++n) {
            int node_id = local_cell2rank_node[e * n_node + n];
            int elem_base = (e * n_node + n) * 3;
            int glob_base = node_id * 3;
            for (int d = 0; d < 3; ++d) {
                local_cell_field[elem_base + d] = rank_node_field[glob_base + d];
            }
        }
    }
}

void gather_cells_from_rank(const std::vector<sem::Real>& rank_node_field,
                            const std::vector<int32_t>& local_cell2rank_node,
                            const std::vector<int32_t>& output_cell_local, int n_node,
                            std::vector<sem::Real>& output_cell_field) {
    for (size_t out_idx = 0; out_idx < output_cell_local.size(); ++out_idx) {
        const size_t local_cell = static_cast<size_t>(output_cell_local[out_idx]);
        const size_t dst_cell_base = out_idx * static_cast<size_t>(n_node) * 3;
        const size_t map_cell_base = local_cell * static_cast<size_t>(n_node);
        for (int n = 0; n < n_node; ++n) {
            const size_t node_id = static_cast<size_t>(local_cell2rank_node[map_cell_base + n]);
            const size_t dst_base = dst_cell_base + static_cast<size_t>(n) * 3;
            const size_t src_base = node_id * 3;
            output_cell_field[dst_base + 0] = rank_node_field[src_base + 0];
            output_cell_field[dst_base + 1] = rank_node_field[src_base + 1];
            output_cell_field[dst_base + 2] = rank_node_field[src_base + 2];
        }
    }
}

void extract_nodes_from_rank(const std::vector<sem::Real>& rank_node_field,
                             const std::vector<int32_t>& output_node_rank,
                             std::vector<sem::Real>& output_node_field) {
    for (size_t out_idx = 0; out_idx < output_node_rank.size(); ++out_idx) {
        const size_t src_base = static_cast<size_t>(output_node_rank[out_idx]) * 3;
        const size_t dst_base = out_idx * 3;
        output_node_field[dst_base + 0] = rank_node_field[src_base + 0];
        output_node_field[dst_base + 1] = rank_node_field[src_base + 1];
        output_node_field[dst_base + 2] = rank_node_field[src_base + 2];
    }
}

}  // namespace sem