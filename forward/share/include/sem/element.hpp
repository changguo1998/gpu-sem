#pragma once

#include <cstddef>
#include <vector>

#include "sem/types.hpp"

namespace sem {

// -----------------------------------------------------------------------
// compute_element_residual — element-stiffness (internal-force) kernel
//
// Compute the internal force (stiffness residual) for a batch of elements.
// Matrix-free: no global stiffness matrix.
//
// All arrays are element-major contiguous (n_elem blocks of NGLL^3 nodes).
//
// C-PML and SLS attenuation parameters have nullptr defaults — callers
// that don't need them can omit the extra arguments entirely.
//
// The function name is the same for every physics variant (elastic,
// viscoelastic, ...). The correct implementation is selected at link
// time by the library linked (sem_elastic, sem_visco, ...).
// -----------------------------------------------------------------------

void compute_element_residual(
    int n_elem, const sem::Real* dxi_dx, const sem::Real* jacobian, const sem::Real* lambda_,
    const sem::Real* mu_, const sem::Real* derivative_matrix, const sem::Real* weights, int NGLL,
    const sem::Real* displacement, sem::Real* residual, const int32_t* pml_region = nullptr,
    const sem::Real* pml_coef_strain = nullptr, const sem::Real* rmemory_strain = nullptr,
    sem::Real* rmemory_sls = nullptr, sem::Real* strain_old = nullptr,
    const sem::Real* sls_decay = nullptr, const sem::Real* sls_forcing_mu = nullptr,
    const sem::Real* sls_forcing_kappa = nullptr, bool has_attenuation = false);

}  // namespace sem
