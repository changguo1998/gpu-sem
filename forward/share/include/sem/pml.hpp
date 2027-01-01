#pragma once

#include <cstddef>
#include <vector>

// CUDA host+device portability macro
#ifdef __CUDACC__
#define SEM_HOST_DEVICE __host__ __device__
#else
#define SEM_HOST_DEVICE
#endif

#include "sem/types.hpp"

// ============================================================================
// C-PML Strain Correction — named constants, structs, and enums
// All dimension-dependent values derived from NDIM = 3.
// ============================================================================
namespace CpmlStrain {

// --- Spatial dimension (root constant) ---
constexpr int NDIM = 3;

// --- Counts (derived from NDIM) ---
constexpr int NUM_DISPLACEMENT_COMPS = NDIM;
constexpr int NUM_DERIVATIVE_DIRS = NDIM;
constexpr int NUM_CONV_DIRECTIONS = NDIM;
constexpr int NUM_GRADIENT_COMPS = NDIM * NDIM;
constexpr int NUM_OFF_DIAG_GROUPS = NDIM;
constexpr int NUM_DIAG_GROUPS = NDIM;

// --- Coefficient strides ---
constexpr int LINGK_COEFS_PER_GROUP = 1 + NDIM;  // prefactor + NDIM memory dirs
constexpr int DIAG_COEFS_PER_GROUP = 2;          // NOT derived from NDIM
constexpr int COEFS_PER_NODE =
    NUM_OFF_DIAG_GROUPS * LINGK_COEFS_PER_GROUP + NUM_DIAG_GROUPS * DIAG_COEFS_PER_GROUP;

// --- Strain memory strides ---
constexpr int MEMORY_PER_GRADIENT = NDIM;
constexpr int LIJK_MEMORY_PER_NODE = NUM_GRADIENT_COMPS * MEMORY_PER_GRADIENT;  // 27
constexpr int LX_LY_LZ_MEMORY_PER_NODE = 12;  // 4 lx + 4 ly + 4 lz, alpha-conv
constexpr int MEMORY_PER_NODE = LIJK_MEMORY_PER_NODE + LX_LY_LZ_MEMORY_PER_NODE;  // 39

// --- β convolution coefficient strides ---
constexpr int BETA_COEFS_PER_DIR = 3;  // NOT derived from NDIM
constexpr int BETA_COEFS_PER_NODE = NDIM * BETA_COEFS_PER_DIR;
constexpr int BETA_COEF0 = 0;
constexpr int BETA_COEF1 = 1;
constexpr int BETA_COEF2 = 2;

// --- Displacement memory strides ---
constexpr int DISPL_MEM_PER_NODE = NDIM * NDIM;

// --- Displacement field stride ---
constexpr int DISPL_FIELD_PER_NODE = NDIM;

// --- Offsets into pml_coef_strain (derived from group sizes) ---
constexpr int OFFSET_GRAD_WRT_X = 0;
constexpr int OFFSET_GRAD_WRT_Y = OFFSET_GRAD_WRT_X + LINGK_COEFS_PER_GROUP;
constexpr int OFFSET_GRAD_WRT_Z = OFFSET_GRAD_WRT_Y + LINGK_COEFS_PER_GROUP;
constexpr int OFFSET_DUX_DX = OFFSET_GRAD_WRT_Z + LINGK_COEFS_PER_GROUP;
constexpr int OFFSET_DUY_DY = OFFSET_DUX_DX + DIAG_COEFS_PER_GROUP;
constexpr int OFFSET_DUZ_DZ = OFFSET_DUY_DY + DIAG_COEFS_PER_GROUP;

// --- Structs ---
struct OffDiagonalCorrection {
    sem::Real gradient_prefactor;
    sem::Real memory_coef_conv_dir0;
    sem::Real memory_coef_conv_dir1;
    sem::Real memory_coef_conv_dir2;
};

struct DiagonalCorrection {
    sem::Real gradient_prefactor;
    sem::Real memory_coef_local_dir;
};

struct StrainCoefficients {
    OffDiagonalCorrection grad_wrt_x;
    OffDiagonalCorrection grad_wrt_y;
    OffDiagonalCorrection grad_wrt_z;
    DiagonalCorrection dux_dx;
    DiagonalCorrection duy_dy;
    DiagonalCorrection duz_dz;
};

// --- Enums ---
enum Gradient : int {
    DUX_DX = 0,
    DUX_DY = 1,
    DUX_DZ = 2,
    DUY_DX = 3,
    DUY_DY = 4,
    DUY_DZ = 5,
    DUZ_DX = 6,
    DUZ_DY = 7,
    DUZ_DZ = 8
};
enum Component : int { DUX = 0, DUY = 1, DUZ = 2 };
enum Direction : int { DX = 0, DY = 1, DZ = 2 };
enum ConvDir : int { CONV_X = 0, CONV_Y = 1, CONV_Z = 2 };

// --- Helpers ---
constexpr SEM_HOST_DEVICE int gradient_of(int comp, int dir) {
    return comp * NUM_DERIVATIVE_DIRS + dir;
}

/// Compute flat memory offset for C-PML strain memory (node, gradient, component).
inline SEM_HOST_DEVICE size_t strain_memory_offset(size_t node, int gradient, int conv_dir) {
    return node * MEMORY_PER_NODE + gradient * MEMORY_PER_GRADIENT + conv_dir;
}

// --- LX/LY/LZ alpha-convolved memory offsets (after 27 lijk entries) ---
// LX (alpha_x): gradients 4(DUY_DY), 5(DUY_DZ), 7(DUZ_DY), 8(DUZ_DZ)
inline SEM_HOST_DEVICE size_t lx_memory_offset(size_t node, int slot) {
    return node * MEMORY_PER_NODE + LIJK_MEMORY_PER_NODE + slot;
}
// LY (alpha_y): gradients 0(DUX_DX), 2(DUX_DZ), 6(DUZ_DX), 8(DUZ_DZ)
inline SEM_HOST_DEVICE size_t ly_memory_offset(size_t node, int slot) {
    return node * MEMORY_PER_NODE + LIJK_MEMORY_PER_NODE + 4 + slot;
}
// LZ (alpha_z): gradients 0(DUX_DX), 1(DUX_DY), 3(DUY_DX), 4(DUY_DY)
inline SEM_HOST_DEVICE size_t lz_memory_offset(size_t node, int slot) {
    return node * MEMORY_PER_NODE + LIJK_MEMORY_PER_NODE + 8 + slot;
}
// Mapping from gradient component to lx/ly/lz slot (returns -1 if not used)
inline SEM_HOST_DEVICE int lx_slot_for_grad(int gradient) {
    switch (gradient) {
        case DUY_DY:
            return 0;
        case DUY_DZ:
            return 1;
        case DUZ_DY:
            return 2;
        case DUZ_DZ:
            return 3;
        default:
            return -1;
    }
}
/// Map strain gradient index (0..8) to C-PML lx/lz memory slot.
inline SEM_HOST_DEVICE int ly_slot_for_grad(int gradient) {
    switch (gradient) {
        case DUX_DX:
            return 0;
        case DUX_DZ:
            return 1;
        case DUZ_DX:
            return 2;
        case DUZ_DZ:
            return 3;
        default:
            return -1;
    }
}
/// Map strain gradient index (0..8) to C-PML ly/lz memory slot (z-reduced).
inline SEM_HOST_DEVICE int lz_slot_for_grad(int gradient) {
    switch (gradient) {
        case DUX_DX:
            return 0;
        case DUX_DY:
            return 1;
        case DUY_DX:
            return 2;
        case DUY_DY:
            return 3;
        default:
            return -1;
    }
}
// Direction for lx/ly/lz alpha convolution
inline SEM_HOST_DEVICE int lx_conv_dir() {
    return CONV_X;
}
/// Return ly direction index for C-PML strain convolution group.
inline SEM_HOST_DEVICE int ly_conv_dir() {
    return CONV_Y;
}
/// Return lz direction index for C-PML strain convolution group.
inline SEM_HOST_DEVICE int lz_conv_dir() {
    return CONV_Z;
}

inline SEM_HOST_DEVICE StrainCoefficients load_strain_coefficients(const sem::Real* flat,
                                                                   size_t node) {
    const sem::Real* base = flat + node * COEFS_PER_NODE;
    StrainCoefficients c;
    c.grad_wrt_x = {base[OFFSET_GRAD_WRT_X + 0], base[OFFSET_GRAD_WRT_X + 1],
                    base[OFFSET_GRAD_WRT_X + 2], base[OFFSET_GRAD_WRT_X + 3]};
    c.grad_wrt_y = {base[OFFSET_GRAD_WRT_Y + 0], base[OFFSET_GRAD_WRT_Y + 1],
                    base[OFFSET_GRAD_WRT_Y + 2], base[OFFSET_GRAD_WRT_Y + 3]};
    c.grad_wrt_z = {base[OFFSET_GRAD_WRT_Z + 0], base[OFFSET_GRAD_WRT_Z + 1],
                    base[OFFSET_GRAD_WRT_Z + 2], base[OFFSET_GRAD_WRT_Z + 3]};
    c.dux_dx = {base[OFFSET_DUX_DX + 0], base[OFFSET_DUX_DX + 1]};
    c.duy_dy = {base[OFFSET_DUY_DY + 0], base[OFFSET_DUY_DY + 1]};
    c.duz_dz = {base[OFFSET_DUZ_DZ + 0], base[OFFSET_DUZ_DZ + 1]};
    return c;
}

}  // namespace CpmlStrain

namespace sem {

// ---------------------------------------------------------------------------
// C-PML functions (recursive convolution, Wang et al. 2006)
// ---------------------------------------------------------------------------

std::vector<int32_t> cpml_wall_nodes(const RankData& part, const ConfigData& config);
void zero_wall_field(const RankData& part, std::vector<Real>& field);
void reset_wall_memory(RankData& part);

/// Initialize C-PML memory state arrays.
///
/// Allocates and zero-initializes pml_displ_old, pml_displ_new,
/// rmemory_displ, and rmemory_strain based on the number of PML elements.
///
/// @param[in,out] part     RankData with C-PML coefficients loaded
/// @param[in] n_node       NGLL^3 (nodes per element)
void cpml_initialize(RankData& part, int n_node);

/// Save PML displacement field BEFORE Newmark predictor (uses old fields).
///
/// PML_displ_old = u + (1-2θ)/2 * dt * v + (1-θ)/2 * dt² * a
///
/// Matches SPECFEM3D update_displ_elastic_PML called BEFORE the predictor
/// (update_displacement_scheme.f90:296). Uses the OLD displacement, velocity,
/// and acceleration (pre-predictor state).
///
/// @param[in,out] part     RankData with PML displacement fields
/// @param[in] displacement Global displacement array [n_rank_dof] (old)
/// @param[in] velocity     Global velocity array [n_rank_dof] (old)
/// @param[in] acceleration Global acceleration array [n_rank_dof] (old)
/// @param[in] solver_dt    Solver timestep
/// @param[in] n_node       NGLL^3
void cpml_save_displ_old(RankData& part, const std::vector<sem::Real>& displacement,
                         const std::vector<sem::Real>& velocity,
                         const std::vector<sem::Real>& acceleration, sem::Real solver_dt,
                         int n_node);

/// Save PML displacement field AFTER Newmark predictor (uses predicted fields).
///
/// PML_displ_new = u_tilde + (1-2θ)/2 * dt * v_pred
/// where v_pred = v + dt/2 * a (predicted velocity, matching SPECFEM3D's
/// in-place predictor veloc += dt/2*accel).
/// No acceleration term because accel = 0 after predictor.
///
/// Matches SPECFEM3D update_displ_elastic_PML called AFTER the predictor
/// (update_displacement_scheme.f90:305). Uses the PREDICTED displacement
/// (displacement_tilde) and PREDICTED velocity.
///
/// @param[in,out] part              RankData with PML displacement fields
/// @param[in] displacement_tilde    Predicted displacement [n_rank_dof]
/// @param[in] velocity              Global velocity array [n_rank_dof] (old)
/// @param[in] acceleration          Global acceleration array [n_rank_dof] (old)
/// @param[in] solver_dt             Solver timestep
/// @param[in] n_node                NGLL^3
void cpml_save_displ_new(RankData& part, const std::vector<sem::Real>& displacement_tilde,
                         const std::vector<sem::Real>& velocity,
                         const std::vector<sem::Real>& acceleration, sem::Real solver_dt,
                         int n_node);

/// Update C-PML displacement memory variables.
///
/// For each PML element and GLL node:
///   rmemory[d] = coef0_α[d] * rmemory[d]
///              + coef1_α[d] * PML_displ_new
///              + coef2_α[d] * PML_displ_old
///
/// @param[in,out] part     RankData with memory variables and coefficients
/// @param[in] n_node       NGLL^3
void cpml_update_displ_memory(RankData& part, int n_node);

/// Update C-PML strain memory variables via β convolution.
///
/// For each PML element and GLL node:
///   1. Compute 9 reference-space gradients of pml_displ_new and pml_displ_old
///      using the GLL derivative matrix D.
///   2. Transform to physical gradients using the inverse Jacobian dxi_dx.
///   3. Update rmemory_strain using β convolution coefficients.
///
/// @param[in,out] part               RankData with memory variables and coefficients
/// @param[in]     derivative_matrix  GLL derivative matrix [NGLL * NGLL]
/// @param[in]     weights            GLL quadrature weights [NGLL]
/// @param[in]     NGLL               Number of GLL points per axis
void cpml_update_strain_memory(RankData& part, const sem::Real* derivative_matrix,
                               const sem::Real* weights, int NGLL);

/// Compute C-PML acceleration contribution and add to element-local residual.
///
/// For each PML element and GLL node:
///   residual += w * ρ * J * (Ā₁*v_pred + Ā₂*u_pred + Ā₃*mem_x + Ā₄*mem_y + Ā₅*mem_z)
///
/// Uses PREDICTED displacement (u_pred = displacement_tilde) and PREDICTED
/// velocity (v_pred = v + dt/2 * a), matching SPECFEM3D's in-place predictor
/// which modifies displ and veloc before pml_compute_accel_contribution.
///
/// @param[in] part               RankData with C-PML coefficients and memory
/// @param[in] displacement_tilde Predicted displacement [n_rank_dof]
/// @param[in] velocity           Global velocity array [n_rank_dof] (old)
/// @param[in] acceleration       Global acceleration array [n_rank_dof] (old)
/// @param[in] solver_dt          Solver timestep
/// @param[in] local_cell2rank_node  Element-to-rank-node mapping
/// @param[in] gll_weights        GLL quadrature weights [NGLL]
/// @param[in,out] residual       Element-local residual [n_local_cell * n_node * 3]
/// @param[in] n_local_cell       Number of local elements
/// @param[in] n_node             NGLL^3
void cpml_accel_contribution(const RankData& part,
                             const std::vector<sem::Real>& displacement_tilde,
                             const std::vector<sem::Real>& velocity,
                             const std::vector<sem::Real>& acceleration, sem::Real solver_dt,
                             const std::vector<int32_t>& local_cell2rank_node,
                             const std::vector<sem::Real>& gll_weights,
                             std::vector<sem::Real>& residual, int n_local_cell, int n_node);

}  // namespace sem
