#pragma once
/// \file kernel_helpers.hpp
/// \brief Shared element kernel helpers — geometry/mechanics primitives
///        independent of the constitutive stress model.
///
/// Four inline functions extracted from the elastic element kernel:
///   1. compute_reference_gradient   — GLL derivative → dudξ/dη/dζ
///   2. transform_to_physical        — reference → physical gradient
///   3. compute_strain_tensor        — symmetric strain ε = ½(∇u + ∇uᵀ)
///   4. scatter_residual             — stress → residual via GLL quadrature
///
/// These are pure geometric/mechanical primitives.  Different constitutive
/// models (elastic, viscoelastic, poroelastic) reuse all five and only
/// replace the stress computation that sits between #4 and #5.

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <tuple>

#include "gf/pml.hpp"

namespace gf {

// ---------------------------------------------------------------------------
// 1. Reference-space displacement gradient (GLL derivative)
// ---------------------------------------------------------------------------
/// Compute dudξ, dudη, dudζ at GLL node (i,j,k) inside one element.
///
/// \param[in]  i, j, k   GLL node index within the element
/// \param[in]  NGLL      number of GLL points per dimension
/// \param[in]  D         GLL derivative matrix  [NGLL × NGLL], row-major
/// \param[in]  elem_u    element displacement    [NGLL³ × 3], flat
/// \param[out] dudxi     3-component gradient along ξ
/// \param[out] dudeta    3-component gradient along η
/// \param[out] dudzeta   3-component gradient along ζ
inline void compute_reference_gradient(int i, int j, int k, int NGLL, const gf::Real* __restrict D,
                                       const gf::Real* __restrict elem_u,
                                       gf::Real* __restrict dudxi, gf::Real* __restrict dudeta,
                                       gf::Real* __restrict dudzeta) {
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
        const gf::Real Di_s = D[i * NGLL + s];
        const gf::Real Dj_s = D[j * NGLL + s];
        const gf::Real Dk_s = D[k * NGLL + s];

        const int n_sjk = (s * NGLL + j) * NGLL + k;
        const int n_isk = (i * NGLL + s) * NGLL + k;
        const int n_ijs = (i * NGLL + j) * NGLL + s;

        for (int dir = 0; dir < 3; ++dir) {
            // GLL derivatives annihilate constants. Subtract the center to avoid FP32
            // cancellation.
            const gf::Real u_center =
                gf::single_precision ? elem_u[3 * ((i * NGLL + j) * NGLL + k) + dir] : 0;
            dudxi[dir] += Di_s * (elem_u[3 * n_sjk + dir] - u_center);
            dudeta[dir] += Dj_s * (elem_u[3 * n_isk + dir] - u_center);
            dudzeta[dir] += Dk_s * (elem_u[3 * n_ijs + dir] - u_center);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Transform reference gradient → physical gradient
// ---------------------------------------------------------------------------
/// Apply inverse Jacobian to convert reference-space gradients to
/// physical-space gradients.
///
/// \param[in]  dudxi, dudeta, dudzeta   reference gradient (3-vectors)
/// \param[in]  dd  inverse Jacobian [9]:
///                 dd[0..2] = (dξ/dx, dη/dx, dζ/dx)
///                 dd[3..5] = (dξ/dy, dη/dy, dζ/dy)
///                 dd[6..8] = (dξ/dz, dη/dz, dζ/dz)
/// \param[out] du_dx  physical gradient [3][3]:
///                    du_dx[comp][0]=∂/∂x, [1]=∂/∂y, [2]=∂/∂z
inline void transform_to_physical(const gf::Real dudxi[3], const gf::Real dudeta[3],
                                  const gf::Real dudzeta[3], const gf::Real dd[9],
                                  gf::Real du_dx[3][3]) {
    for (int comp = 0; comp < 3; ++comp) {
        du_dx[comp][0] = dudxi[comp] * dd[0] + dudeta[comp] * dd[1] + dudzeta[comp] * dd[2];
        du_dx[comp][1] = dudxi[comp] * dd[3] + dudeta[comp] * dd[4] + dudzeta[comp] * dd[5];
        du_dx[comp][2] = dudxi[comp] * dd[6] + dudeta[comp] * dd[7] + dudzeta[comp] * dd[8];
    }
}

// ---------------------------------------------------------------------------
// 3. Symmetric strain tensor
// ---------------------------------------------------------------------------
/// Compute symmetric infinitesimal strain from the displacement gradient.
///
/// \param[in]  du_dx  physical displacement gradient [3][3]
/// \param[out] eps    symmetric strain tensor [3][3]
inline void compute_strain_tensor(const gf::Real du_dx[3][3], gf::Real eps[3][3]) {
    for (int l = 0; l < 3; ++l) {
        for (int m = 0; m < 3; ++m) {
            eps[l][m] = 0.5f * (du_dx[l][m] + du_dx[m][l]);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Residual scatter (GLL quadrature assembly)
// ---------------------------------------------------------------------------
/// Scatter the stress contribution at GLL node (i,j,k) to the element
/// residual vector via the weak-form gradient of the Lagrange basis.
///
/// Computes:  r -= σ : ∇N · J · w_i w_j w_k   for all NGLL nodes
/// in the ξ, η, ζ directions.
///
/// \param[in]  i, j, k    GLL node index within the element
/// \param[in]  NGLL       number of GLL points per dimension
/// \param[in]  sigma      stress tensor [3][3] at this node
/// \param[in]  dd         inverse Jacobian [9] (same layout as transform_to_physical)
/// \param[in]  D          GLL derivative matrix  [NGLL × NGLL]
/// \param[in]  weights    GLL quadrature weights [NGLL]
/// \param[in]  jacobian_det   |J| at this node
/// \param[in,out] elem_r  element residual [NGLL³ × 3], accumulated
inline void scatter_residual(int i, int j, int k, int NGLL, const gf::Real sigma[3][3],
                             const gf::Real dd[9], const gf::Real* __restrict D,
                             const gf::Real* __restrict weights, gf::Real jacobian_det,
                             gf::Real* __restrict elem_r) {
    const gf::Real factor = jacobian_det * weights[i] * weights[j] * weights[k];

    // --- ξ-direction: contributions to nodes (s, j, k) ---
    for (int s = 0; s < NGLL; ++s) {
        const gf::Real Dis = D[i * NGLL + s];
        const gf::Real gradN[3] = {Dis * dd[0], Dis * dd[3], Dis * dd[6]};
        const int n_s = (s * NGLL + j) * NGLL + k;
        elem_r[3 * n_s + 0] -=
            (sigma[0][0] * gradN[0] + sigma[1][0] * gradN[1] + sigma[2][0] * gradN[2]) * factor;
        elem_r[3 * n_s + 1] -=
            (sigma[0][1] * gradN[0] + sigma[1][1] * gradN[1] + sigma[2][1] * gradN[2]) * factor;
        elem_r[3 * n_s + 2] -=
            (sigma[0][2] * gradN[0] + sigma[1][2] * gradN[1] + sigma[2][2] * gradN[2]) * factor;
    }

    // --- η-direction: contributions to nodes (i, s, k) ---
    for (int s = 0; s < NGLL; ++s) {
        const gf::Real Djs = D[j * NGLL + s];
        const gf::Real gradN[3] = {Djs * dd[1], Djs * dd[4], Djs * dd[7]};
        const int n_s = (i * NGLL + s) * NGLL + k;
        elem_r[3 * n_s + 0] -=
            (sigma[0][0] * gradN[0] + sigma[1][0] * gradN[1] + sigma[2][0] * gradN[2]) * factor;
        elem_r[3 * n_s + 1] -=
            (sigma[0][1] * gradN[0] + sigma[1][1] * gradN[1] + sigma[2][1] * gradN[2]) * factor;
        elem_r[3 * n_s + 2] -=
            (sigma[0][2] * gradN[0] + sigma[1][2] * gradN[1] + sigma[2][2] * gradN[2]) * factor;
    }

    // --- ζ-direction: contributions to nodes (i, j, s) ---
    for (int s = 0; s < NGLL; ++s) {
        const gf::Real Dks = D[k * NGLL + s];
        const gf::Real gradN[3] = {Dks * dd[2], Dks * dd[5], Dks * dd[8]};
        const int n_s = (i * NGLL + j) * NGLL + s;
        elem_r[3 * n_s + 0] -=
            (sigma[0][0] * gradN[0] + sigma[1][0] * gradN[1] + sigma[2][0] * gradN[2]) * factor;
        elem_r[3 * n_s + 1] -=
            (sigma[0][1] * gradN[0] + sigma[1][1] * gradN[1] + sigma[2][1] * gradN[2]) * factor;
        elem_r[3 * n_s + 2] -=
            (sigma[0][2] * gradN[0] + sigma[1][2] * gradN[1] + sigma[2][2] * gradN[2]) * factor;
    }
}

// ---------------------------------------------------------------------------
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
inline void compute_pml_non_symmetric_stress(size_t global_node, const gf::Real du_dx[3][3],
                                             gf::Real lambda, gf::Real mu,
                                             const gf::Real* pml_coef_strain,
                                             const gf::Real* rmemory_strain,
                                             gf::Real sigma[3][3]) {
    using namespace CpmlStrain;
    StrainCoefficients c = load_strain_coefficients(pml_coef_strain, global_node);

    auto mem = [&](int comp, int dir) -> std::tuple<gf::Real, gf::Real, gf::Real> {
        size_t b = strain_memory_offset(global_node, gradient_of(comp, dir), 0);
        return {rmemory_strain[b + CONV_X], rmemory_strain[b + CONV_Y],
                rmemory_strain[b + CONV_Z]};
    };

    gf::Real Gx = c.grad_wrt_x.gradient_prefactor;
    gf::Real Mxz = c.grad_wrt_x.memory_coef_conv_dir0;
    gf::Real Mxy = c.grad_wrt_x.memory_coef_conv_dir1;
    gf::Real Mxx = c.grad_wrt_x.memory_coef_conv_dir2;
    gf::Real Gy = c.grad_wrt_y.gradient_prefactor;
    gf::Real Myx = c.grad_wrt_y.memory_coef_conv_dir0;
    gf::Real Myy = c.grad_wrt_y.memory_coef_conv_dir1;
    gf::Real Myz = c.grad_wrt_y.memory_coef_conv_dir2;
    gf::Real Gz = c.grad_wrt_z.gradient_prefactor;
    gf::Real Mzx = c.grad_wrt_z.memory_coef_conv_dir0;
    gf::Real Mzz = c.grad_wrt_z.memory_coef_conv_dir1;
    gf::Real Mzy = c.grad_wrt_z.memory_coef_conv_dir2;
    gf::Real Lx0 = c.dux_dx.gradient_prefactor;
    gf::Real Lx1 = c.dux_dx.memory_coef_local_dir;
    gf::Real Ly0 = c.duy_dy.gradient_prefactor;
    gf::Real Ly1 = c.duy_dy.memory_coef_local_dir;
    gf::Real Lz0 = c.duz_dz.gradient_prefactor;
    gf::Real Lz1 = c.duz_dz.memory_coef_local_dir;
    gf::Real l2m = lambda + 2.0f * mu;

    // LX/LY/LZ memory (alpha-convolved, separate from lijk beta memory)
    auto lx_mem = [&](int grad) -> gf::Real {
        int slot = lx_slot_for_grad(grad);
        return slot >= 0 ? rmemory_strain[lx_memory_offset(global_node, slot)] : 0.0f;
    };
    auto ly_mem = [&](int grad) -> gf::Real {
        int slot = ly_slot_for_grad(grad);
        return slot >= 0 ? rmemory_strain[ly_memory_offset(global_node, slot)] : 0.0f;
    };
    auto lz_mem = [&](int grad) -> gf::Real {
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

    sigma[0][0] = l2m * (Gx * du_dx[DUX][DX] + Mxz * mz_00 + Mxy * my_00 + Mxx * mx_00) +
                  lambda * (Lz0 * du_dx[DUY][DY] + Lz1 * lz_mem(DUY_DY)) +
                  lambda * (Ly0 * du_dx[DUZ][DZ] + Ly1 * ly_mem(DUZ_DZ));
    sigma[1][0] = mu * (Gy * du_dx[DUX][DY] + Myx * mx_01 + Myy * mz_01 + Myz * my_01) +
                  mu * (Lz0 * du_dx[DUY][DX] + Lz1 * lz_mem(DUY_DX));
    sigma[2][0] = mu * (Ly0 * du_dx[DUZ][DX] + Ly1 * ly_mem(DUZ_DX)) +
                  mu * (Gz * du_dx[DUX][DZ] + Mzx * mx_02 + Mzz * my_02 + Mzy * mz_02);

    auto [mx_12, my_12, mz_12] = mem(DUY, DZ);
    auto [mx_21, my_21, mz_21] = mem(DUZ, DY);

    sigma[0][1] = mu * (Lz0 * du_dx[DUX][DY] + Lz1 * lz_mem(DUX_DY)) +
                  mu * (Gx * du_dx[DUY][DX] + Mxz * mz_10 + Mxy * my_10 + Mxx * mx_10);
    sigma[1][1] = lambda * (Lz0 * du_dx[DUX][DX] + Lz1 * lz_mem(DUX_DX)) +
                  l2m * (Gy * du_dx[DUY][DY] + Myx * mx_11 + Myy * mz_11 + Myz * my_11) +
                  lambda * (Lx0 * du_dx[DUZ][DZ] + Lx1 * lx_mem(DUZ_DZ));
    sigma[2][1] = mu * (Lx0 * du_dx[DUZ][DY] + Lx1 * lx_mem(DUZ_DY)) +
                  mu * (Gz * du_dx[DUY][DZ] + Mzx * mx_12 + Mzz * my_12 + Mzy * mz_12);

    sigma[0][2] = mu * (Gx * du_dx[DUZ][DX] + Mxz * mz_20 + Mxy * my_20 + Mxx * mx_20) +
                  mu * (Ly0 * du_dx[DUX][DZ] + Ly1 * ly_mem(DUX_DZ));
    sigma[1][2] = mu * (Gy * du_dx[DUZ][DY] + Myx * mx_21 + Myy * mz_21 + Myz * my_21) +
                  mu * (Lx0 * du_dx[DUY][DZ] + Lx1 * lx_mem(DUY_DZ));
    sigma[2][2] = lambda * (Ly0 * du_dx[DUX][DX] + Ly1 * ly_mem(DUX_DX)) +
                  lambda * (Lx0 * du_dx[DUY][DY] + Lx1 * lx_mem(DUY_DY)) +
                  l2m * (Gz * du_dx[DUZ][DZ] + Mzx * mx_22 + Mzz * my_22 + Mzy * mz_22);
}

}  // namespace gf
