// forward/share/src/exchange_noop.cpp
//
// No-op MPI halo exchange for single-process (non-MPI) builds.
// Used by sem_solver_*_cuda (single-GPU, no MPI).

#include "sem/exchange.hpp"

namespace sem {

void exchange_halo(const std::vector<RankData::ExchangePattern>& /*patterns*/,
                   std::vector<sem::Real>& /*field*/, int /*n_dof_per_node*/) {
    // No-op: single process has no neighbors to exchange with.
}

void exchange_halo_max(const std::vector<RankData::ExchangePattern>& /*patterns*/,
                       std::vector<double>& /*field*/, int /*n_dof_per_node*/) {
    // No-op: single process has no neighbors to exchange with.
}

}  // namespace sem