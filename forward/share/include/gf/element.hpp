#pragma once

#include <cstddef>
#include <vector>

#include "gf/types.hpp"

namespace gf {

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
// time by the library linked (libgf_elastic, libgf_visco, ...).
// -----------------------------------------------------------------------

void compute_element_residual(
    int n_elem, const gf::Real* dxi_dx, const gf::Real* jacobian, const gf::Real* lambda_,
    const gf::Real* mu_, const gf::Real* D, const gf::Real* weights, int NGLL, const gf::Real* u,
    gf::Real* r, const int32_t* pml_region = nullptr, const gf::Real* pml_coef_strain = nullptr,
    const gf::Real* rmemory_strain = nullptr, gf::Real* rmemory_sls = nullptr,
    gf::Real* strain_old = nullptr, const gf::Real* sls_decay = nullptr,
    const gf::Real* sls_forcing_mu = nullptr, const gf::Real* sls_forcing_kappa = nullptr,
    bool has_attenuation = false);

}  // namespace gf
