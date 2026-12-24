/**
 * @file element_cuda.cu
 * @brief CUDA compute_element_residual — elastic.
 *
 * Batched kernel: grid.x = n_elem (one block per element), one thread per
 * GLL node (i,j,k).  Calls the five shared geometry/mechanics helpers from
 * kernel_helpers.cuh and inserts elastic isotropic stress.
 */

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "sem/cuda_check.hpp"
#include "sem/cuda_device_manager.hpp"
#include "sem/cuda_step.hpp"
#include "sem/element.hpp"
#include "sem/kernel_helpers.cuh"
#include "sem/pml.hpp"

namespace sem {

// -----------------------------------------------------------------------
// Device helpers
// -----------------------------------------------------------------------

/// 1D flat index from (i, j, k) within an element.
__device__ static inline int idx(int i, int j, int k, int NGLL) {
    return (i * NGLL + j) * NGLL + k;
}

// -----------------------------------------------------------------------
// Element residual kernel (batched over all local elements)
// -----------------------------------------------------------------------

__global__ void element_residual_kernel(
    const sem::Real* __restrict__ dxi_dx, const sem::Real* __restrict__ jacobian,
    const sem::Real* __restrict__ lambda_, const sem::Real* __restrict__ mu_,
    const sem::Real* __restrict__ derivative_matrix, const sem::Real* __restrict__ weights,
    int NGLL, const sem::Real* __restrict__ displacement, sem::Real* residual,
    const int32_t* __restrict__ pml_region, const sem::Real* __restrict__ pml_coef_strain,
    const sem::Real* __restrict__ rmemory_strain, sem::Real* __restrict__ rmemory_sls,
    sem::Real* __restrict__ strain_old, const sem::Real* __restrict__ sls_decay,
    const sem::Real* __restrict__ sls_forcing_mu, const sem::Real* __restrict__ sls_forcing_kappa,
    bool has_attenuation) {
    int elem = blockIdx.x;
    int i = threadIdx.x;
    int j = threadIdx.y;
    int k = threadIdx.z;
    if (i >= NGLL || j >= NGLL || k >= NGLL)
        return;

    const size_t n_node = static_cast<size_t>(NGLL) * NGLL * NGLL;
    const size_t elem_offset = static_cast<size_t>(elem) * n_node;
    const int n = idx(i, j, k, NGLL);
    const size_t global_node = elem_offset + static_cast<size_t>(n);

    // --- Material coefficients ---
    sem::Real lambda = lambda_[global_node];
    sem::Real mu = mu_[global_node];
    if (mu <= 0.0f)
        return;

    const sem::Real* node_dxi_dx = &dxi_dx[9 * global_node];

    // Point into this element's displacement sub-array
    const sem::Real* element_displacement = displacement + 3 * elem_offset;

    // --- [1] Reference-space gradient ---
    sem::Real dudxi[3], dudeta[3], dudzeta[3];
    compute_reference_gradient(i, j, k, NGLL, derivative_matrix, element_displacement, dudxi,
                               dudeta, dudzeta);

    // --- [2] Physical gradient ---
    sem::Real displacement_gradient[3][3];
    transform_to_physical(dudxi, dudeta, dudzeta, node_dxi_dx, displacement_gradient);

    // --- [3-5] Stress and scatter ---
    sem::Real stress[3][3];
    if (pml_region && pml_region[elem] != 0) {
        compute_pml_non_symmetric_stress(global_node, displacement_gradient, lambda, mu,
                                         pml_coef_strain, rmemory_strain, stress);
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
    (void)rmemory_sls;
    (void)strain_old;
    (void)sls_decay;
    (void)sls_forcing_mu;
    (void)sls_forcing_kappa;
    (void)has_attenuation;

    // --- [5] Residual scatter (atomicAdd) ---
    scatter_residual(i, j, k, NGLL, stress, node_dxi_dx, derivative_matrix, weights,
                     jacobian[global_node], elem_offset, residual);
}

// -----------------------------------------------------------------------
// Host-side CUDA dispatch: batched element residual
// -----------------------------------------------------------------------

// File-scope persistent device buffer cache.
namespace {
CudaDeviceBuffers g_cuda_buffers;
}  // anonymous namespace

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
    if (n_node > 1024) {
        throw std::runtime_error("NGLL^3 exceeds CUDA block limit of 1024 threads");
    }
    const size_t n_node_total = static_cast<size_t>(n_elem) * n_node;

    // --- Allocate / resize device buffers ---
    if (!g_cuda_buffers.allocated || g_cuda_buffers.n_elem != n_elem ||
        g_cuda_buffers.n_node_per_elem != n_node) {
        if (g_cuda_buffers.allocated) {
            free_device_buffers(g_cuda_buffers);
        }
        g_cuda_buffers = allocate_device_buffers(n_elem, NGLL, dxi_dx, jacobian, lambda_, mu_,
                                                 derivative_matrix, weights);
    } else {
        // Refresh geometry/material so calls of the same size never reuse stale buffers.
        SEM_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_dxi_dx, dxi_dx,
                                  n_node_total * 9 * sizeof(sem::Real), cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_jacobian, jacobian,
                                  n_node_total * sizeof(sem::Real), cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_lambda, lambda_,
                                  n_node_total * sizeof(sem::Real), cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_mu, mu_, n_node_total * sizeof(sem::Real),
                                  cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_derivative_matrix, derivative_matrix,
                                  static_cast<size_t>(NGLL) * NGLL * sizeof(sem::Real),
                                  cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_weights, weights,
                                  static_cast<size_t>(NGLL) * sizeof(sem::Real),
                                  cudaMemcpyHostToDevice));
    }

    int32_t* d_pml_region = nullptr;
    sem::Real* d_pml_coef_strain = nullptr;
    sem::Real* d_rmemory_strain = nullptr;
    if (pml_region && pml_coef_strain && rmemory_strain) {
        const size_t region_bytes = static_cast<size_t>(n_elem) * sizeof(int32_t);
        const size_t coef_bytes = n_node_total * CpmlStrain::COEFS_PER_NODE * sizeof(sem::Real);
        const size_t mem_bytes = n_node_total * CpmlStrain::MEMORY_PER_NODE * sizeof(sem::Real);
        SEM_CUDA_CHECK(cudaMalloc(&d_pml_region, region_bytes));
        SEM_CUDA_CHECK(cudaMalloc(&d_pml_coef_strain, coef_bytes));
        SEM_CUDA_CHECK(cudaMalloc(&d_rmemory_strain, mem_bytes));
        SEM_CUDA_CHECK(cudaMemcpy(d_pml_region, pml_region, region_bytes, cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(
            cudaMemcpy(d_pml_coef_strain, pml_coef_strain, coef_bytes, cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(
            cudaMemcpy(d_rmemory_strain, rmemory_strain, mem_bytes, cudaMemcpyHostToDevice));
    }

    // --- Copy displacement to device ---
    copy_displacement_to_device(g_cuda_buffers, displacement);

    // --- Zero device residual ---
    SEM_CUDA_CHECK(cudaMemset(g_cuda_buffers.d_residual, 0, n_node_total * 3 * sizeof(sem::Real)));

    // --- Launch kernel (one block per element) ---
    dim3 block(NGLL, NGLL, NGLL);
    dim3 grid(n_elem, 1, 1);
    element_residual_kernel<<<grid, block>>>(
        g_cuda_buffers.d_dxi_dx, g_cuda_buffers.d_jacobian, g_cuda_buffers.d_lambda,
        g_cuda_buffers.d_mu, g_cuda_buffers.d_derivative_matrix, g_cuda_buffers.d_weights, NGLL,
        g_cuda_buffers.d_displacement, g_cuda_buffers.d_residual, d_pml_region, d_pml_coef_strain,
        d_rmemory_strain, nullptr, nullptr, nullptr, nullptr, nullptr, false);

    // --- Check for launch errors ---
    SEM_CUDA_CHECK(cudaGetLastError());

    // --- Copy residual back to host ---
    copy_residual_to_host(g_cuda_buffers, residual);

    if (d_pml_region) {
        SEM_CUDA_CHECK(cudaFree(d_pml_region));
        SEM_CUDA_CHECK(cudaFree(d_pml_coef_strain));
        SEM_CUDA_CHECK(cudaFree(d_rmemory_strain));
    }
}

// Element residual kernel launch using pre-existing device pointers (GPU-native mode).
void cuda_launch_element_residual(const CudaDeviceState& state, int ngll, int n_elem) {
    const size_t n_node = static_cast<size_t>(ngll) * ngll * ngll;
    if (n_node > 1024) {
        throw std::runtime_error("NGLL^3 exceeds CUDA block limit of 1024 threads");
    }
    dim3 block(ngll, ngll, ngll);
    dim3 grid(n_elem, 1, 1);

    const sem::Real* d_input =
        state.use_global_dof ? state.d_local_cell_displacement : state.d_displacement_tilde;
    sem::Real* d_output = state.use_global_dof ? state.d_local_cell_residual : state.d_residual;

    SEM_CUDA_CHECK(
        cudaMemset(d_output, 0, static_cast<size_t>(n_elem) * n_node * 3 * sizeof(sem::Real)));
    element_residual_kernel<<<grid, block>>>(
        state.d_dxi_dx, state.d_jacobian, state.d_lambda_, state.d_mu_, state.d_derivative_matrix,
        state.d_weights, ngll, d_input, d_output, state.d_pml_region, state.d_pml_coef_strain,
        state.d_rmemory_strain, nullptr, nullptr, nullptr, nullptr, nullptr, false);
    SEM_CUDA_CHECK(cudaGetLastError());
}

}  // namespace sem
