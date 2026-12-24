#include <cmath>

#include "sem/element.hpp"
#include "sem/gll.hpp"
#include "sem/kernel_helpers.hpp"
#include "sem/pml.hpp"

namespace sem {

// Inline helper: 1D flat index from (i, j, k) in element
static inline int idx(int i, int j, int k, int NGLL) {
    return (i * NGLL + j) * NGLL + k;
}

/// Compute element residual for a batch of elements on CPU — elastic.
///
/// Calls the five shared geometry/mechanics helpers from kernel_helpers.hpp
/// and inserts the elastic isotropic stress law between strain and scatter.
///
/// Guarded: suppressed in CUDA builds (SEM_WITH_CUDA defined) so that CUDA
/// libraries can link element_cpu.cpp without symbol collision with the
/// CUDA implementation in element_cuda.cu.
#ifndef SEM_WITH_CUDA
void compute_element_residual(int n_elem, const sem::Real* dxi_dx, const sem::Real* jacobian,
                              const sem::Real* lambda_, const sem::Real* mu_,
                              const sem::Real* derivative_matrix, const sem::Real* weights,
                              int NGLL, const sem::Real* displacement, sem::Real* residual,
                              const int32_t* pml_region, const sem::Real* pml_coef_strain,
                              const sem::Real* rmemory_strain, sem::Real* /*rmemory_sls*/,
                              sem::Real* /*strain_old*/, const sem::Real* /*sls_decay*/,
                              const sem::Real* /*sls_forcing_mu*/,
                              const sem::Real* /*sls_forcing_kappa*/, bool /*has_attenuation*/) {
    const int n_node = NGLL * NGLL * NGLL;

    for (int elem = 0; elem < n_elem; ++elem) {
        const size_t elem_offset = static_cast<size_t>(elem) * n_node;
        const sem::Real* elem_dxi_dx = dxi_dx + elem_offset * 9;
        const sem::Real* elem_jac = jacobian + elem_offset;
        const sem::Real* elem_lambda = lambda_ + elem_offset;
        const sem::Real* elem_mu = mu_ + elem_offset;
        const sem::Real* element_displacement = displacement + elem_offset * 3;
        sem::Real* element_residual = residual + elem_offset * 3;

        for (int i = 0; i < NGLL; ++i) {
            for (int j = 0; j < NGLL; ++j) {
                for (int k = 0; k < NGLL; ++k) {
                    const int n = idx(i, j, k, NGLL);

                    // --- Material coefficients ---
                    const sem::Real lambda = elem_lambda[n];
                    const sem::Real mu = elem_mu[n];
                    if (mu <= 0.0f)
                        continue;

                    const sem::Real* node_dxi_dx = &elem_dxi_dx[9 * n];

                    // --- [1] Reference-space gradient ---
                    sem::Real dudxi[3], dudeta[3], dudzeta[3];
                    compute_reference_gradient(i, j, k, NGLL, derivative_matrix,
                                               element_displacement, dudxi, dudeta, dudzeta);

                    // --- [2] Physical gradient ---
                    sem::Real displacement_gradient[3][3];
                    transform_to_physical(dudxi, dudeta, dudzeta, node_dxi_dx,
                                          displacement_gradient);

                    // --- [3-5] Stress and scatter ---
                    sem::Real stress[3][3];
                    if (pml_region && pml_region[elem] != 0) {
                        const size_t global_node = elem_offset + static_cast<size_t>(n);
                        compute_pml_non_symmetric_stress(global_node, displacement_gradient,
                                                         lambda, mu, pml_coef_strain,
                                                         rmemory_strain, stress);
                    } else {
                        sem::Real strain[3][3];
                        compute_strain_tensor(displacement_gradient, strain);
                        sem::Real strain_trace = strain[0][0] + strain[1][1] + strain[2][2];
                        for (int l = 0; l < 3; ++l) {
                            for (int m = 0; m < 3; ++m) {
                                stress[l][m] = 2.0f * mu * strain[l][m];
                            }
                            stress[l][l] += lambda * strain_trace;
                        }
                    }
                    scatter_residual(i, j, k, NGLL, stress, node_dxi_dx, derivative_matrix,
                                     weights, elem_jac[n], element_residual);
                }
            }
        }
    }
}
#endif  // !SEM_WITH_CUDA

}  // namespace sem
