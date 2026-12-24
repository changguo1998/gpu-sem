/**
 * @file element_cuda.cu
 * @brief Viscoelastic CUDA element kernel with SLS attenuation.
 *
 * Calls the five shared __device__ helpers from kernel_helpers.cuh.
 * Replaces elastic isotropic stress with SLS viscoelastic stress:
 *   sigma = sigma_elastic - sum(R_l)
 * and updates SLS memory variables inline.
 */

#include <stdexcept>

#include "gf/attenuation.hpp"
#include "gf/cuda_check.hpp"
#include "gf/cuda_device_manager.hpp"
#include "gf/cuda_step.hpp"
#include "gf/element.hpp"
#include "gf/kernel_helpers.cuh"
#include "gf/pml.hpp"

namespace gf {

namespace {
// 1D flat index within an element
__device__ static inline int idx(int i, int j, int k, int NGLL) {
    return (i * NGLL + j) * NGLL + k;
}
}  // anonymous namespace

// -----------------------------------------------------------------------
// Element residual kernel
// -----------------------------------------------------------------------
__global__ void element_residual_kernel(
    const gf::Real* __restrict__ dxi_dx, const gf::Real* __restrict__ jacobian,
    const gf::Real* __restrict__ lambda_, const gf::Real* __restrict__ mu_,
    const gf::Real* __restrict__ D, const gf::Real* __restrict__ weights, int NGLL,
    const gf::Real* __restrict__ u, gf::Real* r, const int32_t* __restrict__ pml_region,
    const gf::Real* __restrict__ pml_coef_strain, const gf::Real* __restrict__ rmemory_strain,
    gf::Real* __restrict__ rmemory_sls, gf::Real* __restrict__ strain_old,
    const gf::Real* __restrict__ sls_decay, const gf::Real* __restrict__ sls_forcing_mu,
    const gf::Real* __restrict__ sls_forcing_kappa, bool has_attenuation) {
    int e = blockIdx.x;
    int i = threadIdx.x;
    int j = threadIdx.y;
    int k = threadIdx.z;
    if (i >= NGLL || j >= NGLL || k >= NGLL)
        return;

    const size_t n_node = static_cast<size_t>(NGLL) * NGLL * NGLL;
    const size_t elem_offset = static_cast<size_t>(e) * n_node;
    const int n = idx(i, j, k, NGLL);
    const size_t global_node = elem_offset + static_cast<size_t>(n);

    gf::Real lambda = lambda_[global_node];
    gf::Real mu = mu_[global_node];
    if (mu <= 0.0f)
        return;

    const gf::Real* dd = &dxi_dx[9 * global_node];
    const gf::Real* elem_u = u + 3 * elem_offset;

    // [1] Reference-space gradient
    gf::Real dudxi[3], dudeta[3], dudzeta[3];
    compute_reference_gradient(i, j, k, NGLL, D, elem_u, dudxi, dudeta, dudzeta);

    // [2] Physical gradient
    gf::Real du_dx[3][3];
    transform_to_physical(dudxi, dudeta, dudzeta, dd, du_dx);

    // [3-5] PML non-symmetric stress or symmetric SLS path
    gf::Real sigma[3][3];
    if (pml_region && pml_region[e] != 0) {
        compute_pml_non_symmetric_stress(global_node, du_dx, lambda, mu, pml_coef_strain,
                                         rmemory_strain, sigma);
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
            SLS::apply_sls_attenuation(global_node, eps, eps_kk, lambda, mu, rmemory_sls,
                                       strain_old, sls_decay, sls_forcing_mu, sls_forcing_kappa,
                                       sigma);
        }

        // Symmetrize
        sigma[1][0] = sigma[0][1];
        sigma[2][0] = sigma[0][2];
        sigma[2][1] = sigma[1][2];
    }  // end SLS (non-PML) path

    // [5] Residual scatter (atomicAdd)
    scatter_residual(i, j, k, NGLL, sigma, dd, D, weights, jacobian[global_node], elem_offset, r);
}

// -----------------------------------------------------------------------
// CUDA specialization: batched element residual
// -----------------------------------------------------------------------

// File-scope persistent device buffer cache.
namespace {
CudaDeviceBuffers g_cuda_buffers;
}  // anonymous namespace

void compute_element_residual(int n_elem, const gf::Real* dxi_dx, const gf::Real* jacobian,
                              const gf::Real* lambda_, const gf::Real* mu_, const gf::Real* D,
                              const gf::Real* weights, int NGLL, const gf::Real* u, gf::Real* r,
                              const int32_t* pml_region, const gf::Real* pml_coef_strain,
                              const gf::Real* rmemory_strain, gf::Real* rmemory_sls,
                              gf::Real* strain_old, const gf::Real* sls_decay,
                              const gf::Real* sls_forcing_mu, const gf::Real* sls_forcing_kappa,
                              bool has_attenuation) {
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
        g_cuda_buffers =
            allocate_device_buffers(n_elem, NGLL, dxi_dx, jacobian, lambda_, mu_, D, weights);
    } else {
        GF_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_dxi_dx, dxi_dx,
                                 n_node_total * 9 * sizeof(gf::Real), cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_jacobian, jacobian,
                                 n_node_total * sizeof(gf::Real), cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_lambda, lambda_, n_node_total * sizeof(gf::Real),
                                 cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_mu, mu_, n_node_total * sizeof(gf::Real),
                                 cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_D, D,
                                 static_cast<size_t>(NGLL) * NGLL * sizeof(gf::Real),
                                 cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(cudaMemcpy(g_cuda_buffers.d_weights, weights,
                                 static_cast<size_t>(NGLL) * sizeof(gf::Real),
                                 cudaMemcpyHostToDevice));
    }

    int32_t* d_pml_region = nullptr;
    gf::Real* d_pml_coef_strain = nullptr;
    gf::Real* d_rmemory_strain = nullptr;
    if (pml_region && pml_coef_strain && rmemory_strain) {
        const size_t region_bytes = static_cast<size_t>(n_elem) * sizeof(int32_t);
        const size_t coef_bytes = n_node_total * CpmlStrain::COEFS_PER_NODE * sizeof(gf::Real);
        const size_t mem_bytes = n_node_total * CpmlStrain::MEMORY_PER_NODE * sizeof(gf::Real);
        GF_CUDA_CHECK(cudaMalloc(&d_pml_region, region_bytes));
        GF_CUDA_CHECK(cudaMalloc(&d_pml_coef_strain, coef_bytes));
        GF_CUDA_CHECK(cudaMalloc(&d_rmemory_strain, mem_bytes));
        GF_CUDA_CHECK(cudaMemcpy(d_pml_region, pml_region, region_bytes, cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(
            cudaMemcpy(d_pml_coef_strain, pml_coef_strain, coef_bytes, cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(
            cudaMemcpy(d_rmemory_strain, rmemory_strain, mem_bytes, cudaMemcpyHostToDevice));
    }

    gf::Real* d_rmemory_sls = nullptr;
    gf::Real* d_strain_old = nullptr;
    gf::Real* d_sls_decay = nullptr;
    gf::Real* d_sls_forcing_mu = nullptr;
    gf::Real* d_sls_forcing_kappa = nullptr;
    const bool use_sls = has_attenuation && rmemory_sls && strain_old && sls_decay &&
                         sls_forcing_mu && sls_forcing_kappa;
    const size_t sls_mem_bytes = n_node_total * SLS::MEMORY_PER_NODE * sizeof(gf::Real);
    const size_t sls_strain_bytes = n_node_total * SLS::VOIGT_COMPONENTS * sizeof(gf::Real);
    if (use_sls) {
        const size_t decay_bytes = n_node_total * SLS::N_SLS * sizeof(gf::Real);
        const size_t forcing_bytes =
            n_node_total * SLS::N_SLS * SLS::FORCING_WEIGHTS * sizeof(gf::Real);
        GF_CUDA_CHECK(cudaMalloc(&d_rmemory_sls, sls_mem_bytes));
        GF_CUDA_CHECK(cudaMalloc(&d_strain_old, sls_strain_bytes));
        GF_CUDA_CHECK(cudaMalloc(&d_sls_decay, decay_bytes));
        GF_CUDA_CHECK(cudaMalloc(&d_sls_forcing_mu, forcing_bytes));
        GF_CUDA_CHECK(cudaMalloc(&d_sls_forcing_kappa, forcing_bytes));
        GF_CUDA_CHECK(
            cudaMemcpy(d_rmemory_sls, rmemory_sls, sls_mem_bytes, cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(
            cudaMemcpy(d_strain_old, strain_old, sls_strain_bytes, cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(cudaMemcpy(d_sls_decay, sls_decay, decay_bytes, cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(
            cudaMemcpy(d_sls_forcing_mu, sls_forcing_mu, forcing_bytes, cudaMemcpyHostToDevice));
        GF_CUDA_CHECK(cudaMemcpy(d_sls_forcing_kappa, sls_forcing_kappa, forcing_bytes,
                                 cudaMemcpyHostToDevice));
    }

    // --- Copy displacement to device ---
    copy_u_to_device(g_cuda_buffers, u);

    // --- Zero device residual ---
    GF_CUDA_CHECK(cudaMemset(g_cuda_buffers.d_r, 0, n_node_total * 3 * sizeof(gf::Real)));

    // --- Launch kernel (one block per element) ---
    dim3 block(NGLL, NGLL, NGLL);
    dim3 grid(n_elem, 1, 1);
    element_residual_kernel<<<grid, block>>>(
        g_cuda_buffers.d_dxi_dx, g_cuda_buffers.d_jacobian, g_cuda_buffers.d_lambda,
        g_cuda_buffers.d_mu, g_cuda_buffers.d_D, g_cuda_buffers.d_weights, NGLL,
        g_cuda_buffers.d_u, g_cuda_buffers.d_r, d_pml_region, d_pml_coef_strain, d_rmemory_strain,
        d_rmemory_sls, d_strain_old, d_sls_decay, d_sls_forcing_mu, d_sls_forcing_kappa, use_sls);

    // --- Check for launch errors ---
    GF_CUDA_CHECK(cudaGetLastError());

    // --- Copy residual (and updated SLS state) back to host ---
    copy_r_to_host(g_cuda_buffers, r);
    if (use_sls) {
        GF_CUDA_CHECK(
            cudaMemcpy(rmemory_sls, d_rmemory_sls, sls_mem_bytes, cudaMemcpyDeviceToHost));
        GF_CUDA_CHECK(
            cudaMemcpy(strain_old, d_strain_old, sls_strain_bytes, cudaMemcpyDeviceToHost));
        GF_CUDA_CHECK(cudaFree(d_rmemory_sls));
        GF_CUDA_CHECK(cudaFree(d_strain_old));
        GF_CUDA_CHECK(cudaFree(d_sls_decay));
        GF_CUDA_CHECK(cudaFree(d_sls_forcing_mu));
        GF_CUDA_CHECK(cudaFree(d_sls_forcing_kappa));
    }
    if (d_pml_region) {
        GF_CUDA_CHECK(cudaFree(d_pml_region));
        GF_CUDA_CHECK(cudaFree(d_pml_coef_strain));
        GF_CUDA_CHECK(cudaFree(d_rmemory_strain));
    }
}

// -----------------------------------------------------------------------
// Element residual kernel launch (GPU-native mode)
// -----------------------------------------------------------------------
void cuda_launch_element_residual(const CudaDeviceState& state, int ngll, int n_elem) {
    const size_t n_node = static_cast<size_t>(ngll) * ngll * ngll;
    if (n_node > 1024) {
        throw std::runtime_error("NGLL^3 exceeds CUDA block limit of 1024 threads");
    }
    dim3 block(ngll, ngll, ngll);
    dim3 grid(n_elem, 1, 1);

    const gf::Real* d_input =
        state.use_global_dof ? state.d_local_cell_displacement : state.d_displacement_tilde;
    gf::Real* d_output = state.use_global_dof ? state.d_local_cell_residual : state.d_residual;

    GF_CUDA_CHECK(
        cudaMemset(d_output, 0, static_cast<size_t>(n_elem) * n_node * 3 * sizeof(gf::Real)));
    element_residual_kernel<<<grid, block>>>(
        state.d_dxi_dx, state.d_jacobian, state.d_lambda_, state.d_mu_, state.d_D, state.d_weights,
        ngll, d_input, d_output, state.d_pml_region, state.d_pml_coef_strain,
        state.d_rmemory_strain, state.d_rmemory_sls, state.d_strain_old, state.d_sls_decay,
        state.d_sls_forcing_mu, state.d_sls_forcing_kappa, state.has_attenuation);
    GF_CUDA_CHECK(cudaGetLastError());
}

}  // namespace gf
