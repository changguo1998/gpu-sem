// forward/share/src/assembly.cpp
#include "gf/assembly.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace gf {

void scatter_to_rank(const std::vector<gf::Real>& local_cell_residual,
                     const std::vector<int32_t>& local_cell2rank_node, int n_local_cell,
                     int n_node, std::vector<gf::Real>& rank_node_residual) {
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

void gather_from_rank(const std::vector<gf::Real>& rank_node_field,
                      const std::vector<int32_t>& local_cell2rank_node, int n_local_cell,
                      int n_node, std::vector<gf::Real>& local_cell_field) {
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

}  // namespace gf