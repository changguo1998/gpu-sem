/**
 * @file attenuation.hpp
 * @brief SLS (Standard Linear Solid) viscoelastic attenuation constants and helpers.
 */

#ifndef SEM_ATTENUATION_HPP_
#define SEM_ATTENUATION_HPP_

#include <cmath>
#include <cstddef>

#include "sem/precision.hpp"

#ifndef SEM_HOST_DEVICE
#ifdef __CUDACC__
#define SEM_HOST_DEVICE __host__ __device__
#else
#define SEM_HOST_DEVICE
#endif
#endif

// ---------------------------------------------------------------------------
// SLS (Standard Linear Solid) Viscoelastic Attenuation
// ---------------------------------------------------------------------------
// References:
//   - Komatitsch & Tromp (1999), "Introduction to the spectral element method..."
//   - SPECFEM3D attenuation implementation (compute_forces_viscoelastic.F90)

namespace SLS {

// --- Compile-time constants ---
constexpr int N_SLS = 3;             // number of relaxation mechanisms per GLL node
constexpr int NDIM = 3;              // spatial dimensions
constexpr int VOIGT_COMPONENTS = 6;  // independent symmetric stress/strain components
constexpr int MEMORY_PER_NODE = N_SLS * VOIGT_COMPONENTS;  // 18 values per node
constexpr int TAU_PER_NODE = N_SLS * 3;                    // τ_σ + τ_ε,mu + τ_ε,kappa
constexpr int FORCING_WEIGHTS = 2;  // previous/current strain weights per mechanism

enum StrainComponent : int {
    DEVIATORIC_XX = 0,
    DEVIATORIC_YY = 1,
    TRACE = 2,
    XY = 3,
    XZ = 4,
    YZ = 5,
};

// --- Voigt index ---
// Maps 3×3 symmetric tensor indices (l,m) to 1D Voigt index:
//   (0,0)=0  (1,1)=1  (2,2)=2  (0,1)=3  (0,2)=4  (1,2)=5
// Valid only for l,m in {0,1,2}.
inline constexpr int voigt_index(int l, int m) noexcept {
    if (l == m)
        return l;
    if ((l == 0 && m == 1) || (l == 1 && m == 0))
        return 3;
    if ((l == 0 && m == 2) || (l == 2 && m == 0))
        return 4;
    return 5;
}

// --- Flat-array offset helpers ---

/// Offset into rmemory_sls[n_node × MEMORY_PER_NODE] for node, mechanism, voigt.
inline SEM_HOST_DEVICE constexpr size_t sls_memory_offset(size_t node, int mechanism,
                                                          int voigt) noexcept {
    return node * MEMORY_PER_NODE + static_cast<size_t>(mechanism) * VOIGT_COMPONENTS +
           static_cast<size_t>(voigt);
}

/// Offset into a relaxation-time array [n_node × N_SLS].
inline SEM_HOST_DEVICE constexpr size_t tau_offset(size_t node, int mechanism) noexcept {
    return node * N_SLS + static_cast<size_t>(mechanism);
}

/// Offset into strain_old [n_node × VOIGT_COMPONENTS].
inline SEM_HOST_DEVICE constexpr size_t strain_offset(size_t node, int component) noexcept {
    return node * VOIGT_COMPONENTS + static_cast<size_t>(component);
}

/// Offset into a per-mechanism coefficient [n_node × N_SLS].
inline SEM_HOST_DEVICE constexpr size_t coef_offset(size_t node, int mechanism) noexcept {
    return node * N_SLS + static_cast<size_t>(mechanism);
}

/// Offset into forcing coefficients [n_node × N_SLS × FORCING_WEIGHTS].
inline SEM_HOST_DEVICE constexpr size_t forcing_offset(size_t node, int mechanism,
                                                       int time_level) noexcept {
    return (node * N_SLS + static_cast<size_t>(mechanism)) * FORCING_WEIGHTS +
           static_cast<size_t>(time_level);
}

/// Update three-mechanism SLS memory stresses and subtract them from trial elastic stress.
inline SEM_HOST_DEVICE void apply_sls_attenuation(
    size_t global_node, const sem::Real strain[3][3], sem::Real strain_trace, sem::Real lambda,
    sem::Real mu, sem::Real* rmemory_sls, sem::Real* strain_old, const sem::Real* sls_decay,
    const sem::Real* sls_forcing_mu, const sem::Real* sls_forcing_kappa, sem::Real stress[3][3]) {
    const sem::Real dev_xx = strain[0][0] - strain_trace / 3.0f;
    const sem::Real dev_yy = strain[1][1] - strain_trace / 3.0f;
    const sem::Real current_strain[VOIGT_COMPONENTS] = {dev_xx,       dev_yy,       strain_trace,
                                                        strain[0][1], strain[0][2], strain[1][2]};

    const sem::Real kappa = lambda + 2.0f * mu / 3.0f;
    for (int mechanism = 0; mechanism < N_SLS; ++mechanism) {
        const sem::Real decay = sls_decay[coef_offset(global_node, mechanism)];
        const sem::Real mu_previous = sls_forcing_mu[forcing_offset(global_node, mechanism, 0)];
        const sem::Real mu_current = sls_forcing_mu[forcing_offset(global_node, mechanism, 1)];
        const sem::Real kappa_previous =
            sls_forcing_kappa[forcing_offset(global_node, mechanism, 0)];
        const sem::Real kappa_current =
            sls_forcing_kappa[forcing_offset(global_node, mechanism, 1)];

        for (int component = DEVIATORIC_XX; component <= DEVIATORIC_YY; ++component) {
            const size_t memory_offset = sls_memory_offset(global_node, mechanism, component);
            const sem::Real previous = strain_old[strain_offset(global_node, component)];
            rmemory_sls[memory_offset] =
                decay * rmemory_sls[memory_offset] +
                2.0f * mu * (mu_previous * previous + mu_current * current_strain[component]);
        }
        for (int component = XY; component <= YZ; ++component) {
            const size_t memory_offset = sls_memory_offset(global_node, mechanism, component);
            const sem::Real previous = strain_old[strain_offset(global_node, component)];
            rmemory_sls[memory_offset] =
                decay * rmemory_sls[memory_offset] +
                2.0f * mu * (mu_previous * previous + mu_current * current_strain[component]);
        }
        const size_t bulk_offset = sls_memory_offset(global_node, mechanism, TRACE);
        const sem::Real previous_trace = strain_old[strain_offset(global_node, TRACE)];
        rmemory_sls[bulk_offset] =
            decay * rmemory_sls[bulk_offset] +
            kappa * (kappa_previous * previous_trace + kappa_current * strain_trace);
    }

    sem::Real memory_sum[VOIGT_COMPONENTS] = {};
    for (int mechanism = 0; mechanism < N_SLS; ++mechanism) {
        for (int component = 0; component < VOIGT_COMPONENTS; ++component) {
            memory_sum[component] +=
                rmemory_sls[sls_memory_offset(global_node, mechanism, component)];
        }
    }
    stress[0][0] -= memory_sum[DEVIATORIC_XX] + memory_sum[TRACE];
    stress[1][1] -= memory_sum[DEVIATORIC_YY] + memory_sum[TRACE];
    stress[2][2] += memory_sum[DEVIATORIC_XX] + memory_sum[DEVIATORIC_YY] - memory_sum[TRACE];
    stress[0][1] -= memory_sum[XY];
    stress[0][2] -= memory_sum[XZ];
    stress[1][2] -= memory_sum[YZ];

    for (int component = 0; component < VOIGT_COMPONENTS; ++component) {
        strain_old[strain_offset(global_node, component)] = current_strain[component];
    }
}

// --- Coefficient precomputation ---

/// Compute exact piecewise-linear SLS recurrence coefficients for all GLL nodes.
///
/// @param tau_sigma      Per-node τ_σ array [n_node × N_SLS]
/// @param tau_epsilon_mu       Per-node shear τ_ε array [n_node × N_SLS]
/// @param tau_epsilon_kappa    Per-node bulk τ_ε array [n_node × N_SLS]
/// @param n_node         Number of GLL nodes on this rank
/// @param solver_dt      Simulation timestep (seconds)
/// @param[out] decay            exp(-dt/tau_sigma), [n_node × N_SLS]
/// @param[out] forcing_mu       previous/current deviatoric-strain weights
/// @param[out] forcing_kappa    previous/current volumetric-strain weights
void precompute_sls_coefficients(const sem::Real* tau_sigma, const sem::Real* tau_epsilon_mu,
                                 const sem::Real* tau_epsilon_kappa, int n_node,
                                 sem::Real solver_dt, sem::Real* decay, sem::Real* forcing_mu,
                                 sem::Real* forcing_kappa);

}  // namespace SLS

#endif  // SEM_ATTENUATION_HPP_
