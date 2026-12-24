#pragma once
/// \file kernel_helpers.cuh
/// \brief CUDA __device__ versions of the five shared element kernel helpers.
///
/// Counterpart to kernel_helpers.hpp — identical logic with CUDA-specific
/// atomicAdd scatter.  Included from element_cuda.cu.

#include <cstddef>
#include <cstdint>

#include "sem/pml.hpp"

namespace sem {

// ---------------------------------------------------------------------------
// 1. Reference-space displacement gradient (GLL derivative)
// ---------------------------------------------------------------------------
__device__ inline void compute_reference_gradient(
    int i, int j, int k, int NGLL, const sem::Real* __restrict__ derivative_matrix,
    const sem::Real* __restrict__ element_displacement, sem::Real* __restrict__ dudxi,
    sem::Real* __restrict__ dudeta, sem::Real* __restrict__ dudzeta) {
    dudxi[0] = 0.0f;
    dudxi[1] = 0.0f;
    dudxi[2] = 0.0f;
    dudeta[0] = 0.0f;
    dudeta[1] = 0.0f;
    dudeta[2] = 0.0f;
    dudzeta[0] = 0.0f;
    dudzeta[1] = 0.0f;
    dudzeta[2] = 0.0f;

    for (int s = 0; s < NGLL; ++s) {
        const sem::Real Di_s = derivative_matrix[i * NGLL + s];
        const sem::Real Dj_s = derivative_matrix[j * NGLL + s];
        const sem::Real Dk_s = derivative_matrix[k * NGLL + s];

        const int n_sjk = (s * NGLL + j) * NGLL + k;
        const int n_isk = (i * NGLL + s) * NGLL + k;
        const int n_ijs = (i * NGLL + j) * NGLL + s;

        for (int dir = 0; dir < 3; ++dir) {
            // GLL derivatives annihilate constants. Subtract the center to avoid FP32
            // cancellation.
            const sem::Real displacement_center =
                sem::single_precision ? element_displacement[3 * ((i * NGLL + j) * NGLL + k) + dir]
                                      : 0;
            dudxi[dir] += Di_s * (element_displacement[3 * n_sjk + dir] - displacement_center);
            dudeta[dir] += Dj_s * (element_displacement[3 * n_isk + dir] - displacement_center);
            dudzeta[dir] += Dk_s * (element_displacement[3 * n_ijs + dir] - displacement_center);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Transform reference gradient → physical gradient
// ---------------------------------------------------------------------------
__device__ inline void transform_to_physical(const sem::Real dudxi[3], const sem::Real dudeta[3],
                                             const sem::Real dudzeta[3],
                                             const sem::Real node_dxi_dx[9],
                                             sem::Real displacement_gradient[3][3]) {
    for (int comp = 0; comp < 3; ++comp) {
        displacement_gradient[comp][0] = dudxi[comp] * node_dxi_dx[0] +
                                         dudeta[comp] * node_dxi_dx[1] +
                                         dudzeta[comp] * node_dxi_dx[2];
        displacement_gradient[comp][1] = dudxi[comp] * node_dxi_dx[3] +
                                         dudeta[comp] * node_dxi_dx[4] +
                                         dudzeta[comp] * node_dxi_dx[5];
        displacement_gradient[comp][2] = dudxi[comp] * node_dxi_dx[6] +
                                         dudeta[comp] * node_dxi_dx[7] +
                                         dudzeta[comp] * node_dxi_dx[8];
    }
}

// ---------------------------------------------------------------------------
// 3. Symmetric strain tensor
// ---------------------------------------------------------------------------
__device__ inline void compute_strain_tensor(const sem::Real displacement_gradient[3][3],
                                             sem::Real strain[3][3]) {
    for (int l = 0; l < 3; ++l) {
        for (int m = 0; m < 3; ++m) {
            strain[l][m] = 0.5f * (displacement_gradient[l][m] + displacement_gradient[m][l]);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Residual scatter with atomicAdd (CUDA)
// ---------------------------------------------------------------------------
__device__ inline void scatter_residual(
    int i, int j, int k, int NGLL, const sem::Real stress[3][3], const sem::Real node_dxi_dx[9],
    const sem::Real* __restrict__ derivative_matrix, const sem::Real* __restrict__ weights,
    sem::Real jacobian_det, size_t elem_offset, sem::Real* __restrict__ element_residual) {
    const sem::Real factor = jacobian_det * weights[i] * weights[j] * weights[k];

    // --- ξ-direction ---
    for (int s = 0; s < NGLL; ++s) {
        const sem::Real Dis = derivative_matrix[i * NGLL + s];
        const sem::Real gradN[3] = {Dis * node_dxi_dx[0], Dis * node_dxi_dx[3],
                                    Dis * node_dxi_dx[6]};
        const size_t base = 3 * (static_cast<size_t>(elem_offset) + (s * NGLL + j) * NGLL + k);

        sem::Real residual0 =
            -(stress[0][0] * gradN[0] + stress[1][0] * gradN[1] + stress[2][0] * gradN[2]) *
            factor;
        sem::Real residual1 =
            -(stress[0][1] * gradN[0] + stress[1][1] * gradN[1] + stress[2][1] * gradN[2]) *
            factor;
        sem::Real residual2 =
            -(stress[0][2] * gradN[0] + stress[1][2] * gradN[1] + stress[2][2] * gradN[2]) *
            factor;

        atomicAdd(&element_residual[base + 0], residual0);
        atomicAdd(&element_residual[base + 1], residual1);
        atomicAdd(&element_residual[base + 2], residual2);
    }

    // --- η-direction ---
    for (int s = 0; s < NGLL; ++s) {
        const sem::Real Djs = derivative_matrix[j * NGLL + s];
        const sem::Real gradN[3] = {Djs * node_dxi_dx[1], Djs * node_dxi_dx[4],
                                    Djs * node_dxi_dx[7]};
        const size_t base = 3 * (static_cast<size_t>(elem_offset) + (i * NGLL + s) * NGLL + k);

        sem::Real residual0 =
            -(stress[0][0] * gradN[0] + stress[1][0] * gradN[1] + stress[2][0] * gradN[2]) *
            factor;
        sem::Real residual1 =
            -(stress[0][1] * gradN[0] + stress[1][1] * gradN[1] + stress[2][1] * gradN[2]) *
            factor;
        sem::Real residual2 =
            -(stress[0][2] * gradN[0] + stress[1][2] * gradN[1] + stress[2][2] * gradN[2]) *
            factor;

        atomicAdd(&element_residual[base + 0], residual0);
        atomicAdd(&element_residual[base + 1], residual1);
        atomicAdd(&element_residual[base + 2], residual2);
    }

    // --- ζ-direction ---
    for (int s = 0; s < NGLL; ++s) {
        const sem::Real Dks = derivative_matrix[k * NGLL + s];
        const sem::Real gradN[3] = {Dks * node_dxi_dx[2], Dks * node_dxi_dx[5],
                                    Dks * node_dxi_dx[8]};
        const size_t base = 3 * (static_cast<size_t>(elem_offset) + (i * NGLL + j) * NGLL + s);

        sem::Real residual0 =
            -(stress[0][0] * gradN[0] + stress[1][0] * gradN[1] + stress[2][0] * gradN[2]) *
            factor;
        sem::Real residual1 =
            -(stress[0][1] * gradN[0] + stress[1][1] * gradN[1] + stress[2][1] * gradN[2]) *
            factor;
        sem::Real residual2 =
            -(stress[0][2] * gradN[0] + stress[1][2] * gradN[1] + stress[2][2] * gradN[2]) *
            factor;

        atomicAdd(&element_residual[base + 0], residual0);
        atomicAdd(&element_residual[base + 1], residual1);
        atomicAdd(&element_residual[base + 2], residual2);
    }
}

// 3b. C-PML non-symmetric stress (SPECFEM3D three-group formulation)
// ---------------------------------------------------------------------------
/// Compute non-symmetric PML stress from the raw displacement gradient.
///
/// SPECFEM3D uses three independent correction groups (_x, _y, _z) that
/// apply different PML corrections to all 9 gradient components. Each
/// stress column uses a different group, resulting in a non-symmetric
/// stress tensor passed to the standard scatter_residual.
///
/// This replaces the symmetric-strain path for PML elements.
__device__ inline void compute_pml_non_symmetric_stress(
    size_t global_node, const sem::Real displacement_gradient[3][3], sem::Real lambda,
    sem::Real mu, const sem::Real* pml_coef_strain, const sem::Real* rmemory_strain,
    sem::Real stress[3][3]) {
    using namespace CpmlStrain;
    StrainCoefficients c = load_strain_coefficients(pml_coef_strain, global_node);

    auto mem = [&](int comp, int dir) -> std::tuple<sem::Real, sem::Real, sem::Real> {
        size_t b = strain_memory_offset(global_node, gradient_of(comp, dir), 0);
        return {rmemory_strain[b + CONV_X], rmemory_strain[b + CONV_Y],
                rmemory_strain[b + CONV_Z]};
    };

    sem::Real Gx = c.grad_wrt_x.gradient_prefactor;
    sem::Real Mxz = c.grad_wrt_x.memory_coef_conv_dir0;
    sem::Real Mxy = c.grad_wrt_x.memory_coef_conv_dir1;
    sem::Real Mxx = c.grad_wrt_x.memory_coef_conv_dir2;
    sem::Real Gy = c.grad_wrt_y.gradient_prefactor;
    sem::Real Myx = c.grad_wrt_y.memory_coef_conv_dir0;
    sem::Real Myy = c.grad_wrt_y.memory_coef_conv_dir1;
    sem::Real Myz = c.grad_wrt_y.memory_coef_conv_dir2;
    sem::Real Gz = c.grad_wrt_z.gradient_prefactor;
    sem::Real Mzx = c.grad_wrt_z.memory_coef_conv_dir0;
    sem::Real Mzz = c.grad_wrt_z.memory_coef_conv_dir1;
    sem::Real Mzy = c.grad_wrt_z.memory_coef_conv_dir2;
    sem::Real Lx0 = c.dux_dx.gradient_prefactor;
    sem::Real Lx1 = c.dux_dx.memory_coef_local_dir;
    sem::Real Ly0 = c.duy_dy.gradient_prefactor;
    sem::Real Ly1 = c.duy_dy.memory_coef_local_dir;
    sem::Real Lz0 = c.duz_dz.gradient_prefactor;
    sem::Real Lz1 = c.duz_dz.memory_coef_local_dir;
    sem::Real l2m = lambda + 2.0f * mu;

    // LX/LY/LZ memory (alpha-convolved, separate from lijk beta memory)
    auto lx_mem = [&](int grad) -> sem::Real {
        int slot = lx_slot_for_grad(grad);
        return slot >= 0 ? rmemory_strain[lx_memory_offset(global_node, slot)] : 0.0f;
    };
    auto ly_mem = [&](int grad) -> sem::Real {
        int slot = ly_slot_for_grad(grad);
        return slot >= 0 ? rmemory_strain[ly_memory_offset(global_node, slot)] : 0.0f;
    };
    auto lz_mem = [&](int grad) -> sem::Real {
        int slot = lz_slot_for_grad(grad);
        return slot >= 0 ? rmemory_strain[lz_memory_offset(global_node, slot)] : 0.0f;
    };

    auto [mx_00, my_00, mz_00] = mem(DUX, DX);
    auto [mx_01, my_01, mz_01] = mem(DUX, DY);
    auto [mx_02, my_02, mz_02] = mem(DUX, DZ);
    auto [mx_10, my_10, mz_10] = mem(DUY, DX);
    auto [mx_11, my_11, mz_11] = mem(DUY, DY);
    auto [mx_20, my_20, mz_20] = mem(DUZ, DX);
    auto [mx_22, my_22, mz_22] = mem(DUZ, DZ);

    stress[0][0] =
        l2m * (Gx * displacement_gradient[DUX][DX] + Mxz * mz_00 + Mxy * my_00 + Mxx * mx_00) +
        lambda * (Lz0 * displacement_gradient[DUY][DY] + Lz1 * lz_mem(DUY_DY)) +
        lambda * (Ly0 * displacement_gradient[DUZ][DZ] + Ly1 * ly_mem(DUZ_DZ));
    stress[1][0] =
        mu * (Gy * displacement_gradient[DUX][DY] + Myx * mx_01 + Myy * mz_01 + Myz * my_01) +
        mu * (Lz0 * displacement_gradient[DUY][DX] + Lz1 * lz_mem(DUY_DX));
    stress[2][0] =
        mu * (Ly0 * displacement_gradient[DUZ][DX] + Ly1 * ly_mem(DUZ_DX)) +
        mu * (Gz * displacement_gradient[DUX][DZ] + Mzx * mx_02 + Mzz * my_02 + Mzy * mz_02);

    auto [mx_12, my_12, mz_12] = mem(DUY, DZ);
    auto [mx_21, my_21, mz_21] = mem(DUZ, DY);

    stress[0][1] =
        mu * (Lz0 * displacement_gradient[DUX][DY] + Lz1 * lz_mem(DUX_DY)) +
        mu * (Gx * displacement_gradient[DUY][DX] + Mxz * mz_10 + Mxy * my_10 + Mxx * mx_10);
    stress[1][1] =
        lambda * (Lz0 * displacement_gradient[DUX][DX] + Lz1 * lz_mem(DUX_DX)) +
        l2m * (Gy * displacement_gradient[DUY][DY] + Myx * mx_11 + Myy * mz_11 + Myz * my_11) +
        lambda * (Lx0 * displacement_gradient[DUZ][DZ] + Lx1 * lx_mem(DUZ_DZ));
    stress[2][1] =
        mu * (Lx0 * displacement_gradient[DUZ][DY] + Lx1 * lx_mem(DUZ_DY)) +
        mu * (Gz * displacement_gradient[DUY][DZ] + Mzx * mx_12 + Mzz * my_12 + Mzy * mz_12);

    stress[0][2] =
        mu * (Gx * displacement_gradient[DUZ][DX] + Mxz * mz_20 + Mxy * my_20 + Mxx * mx_20) +
        mu * (Ly0 * displacement_gradient[DUX][DZ] + Ly1 * ly_mem(DUX_DZ));
    stress[1][2] =
        mu * (Gy * displacement_gradient[DUZ][DY] + Myx * mx_21 + Myy * mz_21 + Myz * my_21) +
        mu * (Lx0 * displacement_gradient[DUY][DZ] + Lx1 * lx_mem(DUY_DZ));
    stress[2][2] =
        lambda * (Ly0 * displacement_gradient[DUX][DX] + Ly1 * ly_mem(DUX_DX)) +
        lambda * (Lx0 * displacement_gradient[DUY][DY] + Lx1 * lx_mem(DUY_DY)) +
        l2m * (Gz * displacement_gradient[DUZ][DZ] + Mzx * mx_22 + Mzz * my_22 + Mzy * mz_22);
}

}  // namespace sem
