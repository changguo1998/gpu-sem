#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "sem/types.hpp"

namespace sem {

/// Scatter element-local residual to per-rank global residual.
///
/// For each element e and GLL node n,
///   rank_node_residual[3 * local_cell2rank_node[e*n_node+n] + d] += local_cell_residual[3 *
///   (e*n_node+n) + d]
///
/// At shared physical nodes (same node_id), contributions from all
/// sharing elements accumulate.  The global array is zeroed before
/// accumulation.
void scatter_to_rank(const std::vector<sem::Real>& local_cell_residual,
                     const std::vector<int32_t>& local_cell2rank_node, int n_local_cell,
                     int n_node, std::vector<sem::Real>& rank_node_residual);

/// Gather per-rank global field to element-local array.
///
/// For each element e and GLL node n,
///   local_cell_field[3 * (e*n_node+n) + d] = rank_node_field[3 *
///   local_cell2rank_node[e*n_node+n] + d]
void gather_from_rank(const std::vector<sem::Real>& rank_node_field,
                      const std::vector<int32_t>& local_cell2rank_node, int n_local_cell,
                      int n_node, std::vector<sem::Real>& local_cell_field);

/// Gather per-rank global field for a selected subset of local cells only.
void gather_cells_from_rank(const std::vector<sem::Real>& rank_node_field,
                            const std::vector<int32_t>& local_cell2rank_node,
                            const std::vector<int32_t>& output_cell_local, int n_node,
                            std::vector<sem::Real>& output_cell_field);

/// Extract a deduplicated subset of rank-level nodal vector values (3 components/node).
void extract_nodes_from_rank(const std::vector<sem::Real>& rank_node_field,
                             const std::vector<int32_t>& output_node_rank,
                             std::vector<sem::Real>& output_node_field);

}  // namespace sem