#pragma once
#include "sem/precision.hpp"

/// @file
/// Persistent device memory manager for CUDA element residual kernel.
///
/// Manages allocation, deallocation, and H2D/D2H transfers for the
/// read-only mesh data (dxi_dx, jacobian, material, D, weights) and
/// per-timestep fields (displacement u, residual r).
///
/// Device arrays persist across timesteps to avoid repeated cudaMalloc/
/// cudaFree. The manager is a plain struct — no RAII wrappers, no
/// virtual dispatch. Caller owns lifecycle.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "sem/cuda_check.hpp"

namespace sem {

/// Persistent device-side pointers for element residual kernel.
///
/// Allocated once via allocate_device_buffers(), freed via free_device_buffers().
/// After each timestep, copy_displacement_to_device() and copy_residual_to_host() transfer
/// the dynamic fields. Read-only geometry stays on device permanently.
struct CudaDeviceBuffers {
    // --- Read-only geometry (allocated once, never freed mid-loop) ---
    sem::Real* d_dxi_dx = nullptr;             // [n_elem * NGLL^3 * 9]
    sem::Real* d_jacobian = nullptr;           // [n_elem * NGLL^3]
    sem::Real* d_lambda = nullptr;             // [n_elem * NGLL^3]  precomputed λ
    sem::Real* d_mu = nullptr;                 // [n_elem * NGLL^3]  precomputed μ
    sem::Real* d_derivative_matrix = nullptr;  // [NGLL * NGLL]
    sem::Real* d_weights = nullptr;            // [NGLL]

    // --- Per-timestep fields (pinned / transfer each step) ---
    sem::Real* d_displacement = nullptr;  // [n_elem * NGLL^3 * 3]  displacement (predicted)
    sem::Real* d_residual = nullptr;      // [n_elem * NGLL^3 * 3]  residual (output)

    // Sizes (in elements, not bytes)
    int n_elem = 0;
    int n_node_per_elem = 0;  // NGLL^3

    bool allocated = false;
};

/// Allocate device buffers for @p n_elem elements with @p ngll GLL points per axis.
/// Copies read-only mesh data to device. Returns initialized CudaDeviceBuffers.
inline CudaDeviceBuffers allocate_device_buffers(int n_elem, int ngll, const sem::Real* h_dxi_dx,
                                                 const sem::Real* h_jacobian,
                                                 const sem::Real* h_lambda, const sem::Real* h_mu,
                                                 const sem::Real* host_derivative_matrix,
                                                 const sem::Real* h_weights) {
#ifdef SEM_WITH_CUDA
    CudaDeviceBuffers buf;
    buf.n_elem = n_elem;
    buf.n_node_per_elem = ngll * ngll * ngll;

    const size_t n_node_total = static_cast<size_t>(n_elem) * buf.n_node_per_elem;

    // --- Allocate read-only geometry ---
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_dxi_dx, n_node_total * 9 * sizeof(sem::Real)));
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_jacobian, n_node_total * sizeof(sem::Real)));
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_lambda, n_node_total * sizeof(sem::Real)));
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_mu, n_node_total * sizeof(sem::Real)));
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_derivative_matrix, ngll * ngll * sizeof(sem::Real)));
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_weights, ngll * sizeof(sem::Real)));

    // --- Allocate per-timestep fields ---
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_displacement, n_node_total * 3 * sizeof(sem::Real)));
    SEM_CUDA_CHECK(cudaMalloc(&buf.d_residual, n_node_total * 3 * sizeof(sem::Real)));

    // --- Copy read-only data to device ---
    SEM_CUDA_CHECK(cudaMemcpy(buf.d_dxi_dx, h_dxi_dx, n_node_total * 9 * sizeof(sem::Real),
                              cudaMemcpyHostToDevice));
    SEM_CUDA_CHECK(cudaMemcpy(buf.d_jacobian, h_jacobian, n_node_total * sizeof(sem::Real),
                              cudaMemcpyHostToDevice));
    SEM_CUDA_CHECK(cudaMemcpy(buf.d_lambda, h_lambda, n_node_total * sizeof(sem::Real),
                              cudaMemcpyHostToDevice));
    SEM_CUDA_CHECK(
        cudaMemcpy(buf.d_mu, h_mu, n_node_total * sizeof(sem::Real), cudaMemcpyHostToDevice));
    SEM_CUDA_CHECK(cudaMemcpy(buf.d_derivative_matrix, host_derivative_matrix,
                              ngll * ngll * sizeof(sem::Real), cudaMemcpyHostToDevice));
    SEM_CUDA_CHECK(
        cudaMemcpy(buf.d_weights, h_weights, ngll * sizeof(sem::Real), cudaMemcpyHostToDevice));

    buf.allocated = true;
    return buf;
#else
    (void)n_elem;
    (void)ngll;
    (void)h_dxi_dx;
    (void)h_jacobian;
    (void)h_lambda;
    (void)h_mu;
    (void)host_derivative_matrix;
    (void)h_weights;
    fprintf(stderr,
            "CudaDeviceBuffers: CUDA not enabled. Call allocate_device_buffers() only with "
            "SEM_WITH_CUDA.\n");
    std::abort();
#endif
}

/// Free all device buffers.
inline void free_device_buffers(CudaDeviceBuffers& buf) {
#ifdef SEM_WITH_CUDA
    if (!buf.allocated)
        return;
    SEM_CUDA_CHECK(cudaFree(buf.d_dxi_dx));
    SEM_CUDA_CHECK(cudaFree(buf.d_jacobian));
    SEM_CUDA_CHECK(cudaFree(buf.d_lambda));
    SEM_CUDA_CHECK(cudaFree(buf.d_mu));
    SEM_CUDA_CHECK(cudaFree(buf.d_derivative_matrix));
    SEM_CUDA_CHECK(cudaFree(buf.d_weights));
    SEM_CUDA_CHECK(cudaFree(buf.d_displacement));
    SEM_CUDA_CHECK(cudaFree(buf.d_residual));
    buf = CudaDeviceBuffers{};
#else
    (void)buf;
#endif
}

/// Copy predicted displacement from host to device.
inline void copy_displacement_to_device(const CudaDeviceBuffers& buf,
                                        const sem::Real* host_displacement) {
#ifdef SEM_WITH_CUDA
    int n_node_total = buf.n_elem * buf.n_node_per_elem;
    SEM_CUDA_CHECK(cudaMemcpy(buf.d_displacement, host_displacement,
                              n_node_total * 3 * sizeof(sem::Real), cudaMemcpyHostToDevice));
#else
    (void)buf;
    (void)host_displacement;
#endif
}

/// Copy computed residual from device to host.
inline void copy_residual_to_host(const CudaDeviceBuffers& buf, sem::Real* host_residual) {
#ifdef SEM_WITH_CUDA
    int n_node_total = buf.n_elem * buf.n_node_per_elem;
    SEM_CUDA_CHECK(cudaMemcpy(host_residual, buf.d_residual, n_node_total * 3 * sizeof(sem::Real),
                              cudaMemcpyDeviceToHost));
#else
    (void)buf;
    (void)host_residual;
#endif
}

}  // namespace sem