/**
 * @file element_cpu.cpp
 * @brief Viscoelastic CPU element kernel with SLS attenuation.
 *
 * Calls the five shared geometry/mechanics helpers from kernel_helpers.hpp.
 * Replaces the elastic isotropic stress with SLS viscoelastic stress:
 *   sigma = sigma_elastic - sum(R_l)
 * and updates the SLS memory variables inline.
 */

#include "gf/attenuation.hpp"
#include "gf/element.hpp"
#include "gf/kernel_helpers.hpp"
#include "gf/types.hpp"

namespace gf {

namespace {
/// 1D flat index from (i, j, k) within an element.
inline int idx(int i, int j, int k, int NGLL) {
    return (i * NGLL + j) * NGLL + k;
}
}  // anonymous namespace

#ifndef GF_WITH_CUDA
void compute_element_residual(int n_elem, const gf::Real* dxi_dx, const gf::Real* jacobian,
                              const gf::Real* lambda_, const gf::Real* mu_, const gf::Real* D,
                              const gf::Real* weights, int NGLL, const gf::Real* u, gf::Real* r,
                              const int32_t* pml_region, const gf::Real* pml_coef_strain,
                              const gf::Real* rmemory_strain, gf::Real* rmemory_sls,
                              gf::Real* strain_old, const gf::Real* sls_decay,
                              const gf::Real* sls_forcing_mu, const gf::Real* sls_forcing_kappa,
                              bool has_attenuation) {
    const int n_node = NGLL * NGLL * NGLL;

    for (int elem = 0; elem < n_elem; ++elem) {
        const size_t elem_offset = static_cast<size_t>(elem) * n_node;
        const gf::Real* elem_dxi_dx = dxi_dx + elem_offset * 9;
        const gf::Real* elem_jac = jacobian + elem_offset;
        const gf::Real* elem_lambda = lambda_ + elem_offset;
        const gf::Real* elem_mu = mu_ + elem_offset;
        const gf::Real* elem_u = u + elem_offset * 3;
        gf::Real* elem_r = r + elem_offset * 3;

        for (int i = 0; i < NGLL; ++i) {
            for (int j = 0; j < NGLL; ++j) {
                for (int k = 0; k < NGLL; ++k) {
                    const int n = idx(i, j, k, NGLL);
                    const size_t global_node = elem_offset + static_cast<size_t>(n);

                    const gf::Real lambda = elem_lambda[n];
                    const gf::Real mu = elem_mu[n];
                    if (mu <= 0.0f)
                        continue;

                    const gf::Real* dd = &elem_dxi_dx[9 * n];

                    // [1] Reference-space gradient
                    gf::Real dudxi[3], dudeta[3], dudzeta[3];
                    compute_reference_gradient(i, j, k, NGLL, D, elem_u, dudxi, dudeta, dudzeta);

                    // [2] Physical gradient
                    gf::Real du_dx[3][3];
                    transform_to_physical(dudxi, dudeta, dudzeta, dd, du_dx);

                    // [3-5] PML non-symmetric stress or symmetric SLS path
                    gf::Real sigma[3][3];
                    if (pml_region && pml_region[elem] != 0) {
                        compute_pml_non_symmetric_stress(global_node, du_dx, lambda, mu,
                                                         pml_coef_strain, rmemory_strain, sigma);
                    } else {
                        // [4] Strain tensor
                        gf::Real eps[3][3];
                        compute_strain_tensor(du_dx, eps);

                        // === Step A: elastic trial stress ===
                        const gf::Real eps_kk = eps[0][0] + eps[1][1] + eps[2][2];
                        for (int l = 0; l < 3; ++l) {
                            for (int m = 0; m < 3; ++m) {
                                sigma[l][m] = 2.0f * mu * eps[l][m];
                            }
                            sigma[l][l] += lambda * eps_kk;
                        }

                        // === Step B: update and subtract deviatoric and bulk memory ===
                        if (has_attenuation && rmemory_sls != nullptr) {
                            SLS::apply_sls_attenuation(global_node, eps, eps_kk, lambda, mu,
                                                       rmemory_sls, strain_old, sls_decay,
                                                       sls_forcing_mu, sls_forcing_kappa, sigma);
                        }

                        // Symmetrize
                        sigma[1][0] = sigma[0][1];
                        sigma[2][0] = sigma[0][2];
                        sigma[2][1] = sigma[1][2];
                    }  // end SLS (non-PML) path

                    // [5] Residual scatter
                    scatter_residual(i, j, k, NGLL, sigma, dd, D, weights, elem_jac[n], elem_r);
                }
            }
        }
    }
}

#endif  // !GF_WITH_CUDA
}  // namespace gf
