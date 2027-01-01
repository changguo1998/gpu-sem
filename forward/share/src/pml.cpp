// forward/share/src/pml.cpp
#include "sem/pml.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

namespace sem {

// ---------------------------------------------------------------------------
// C-PML constants (Wang et al. 2006)
// ---------------------------------------------------------------------------

static constexpr sem::Real THETA = 1.0f / 8.0f;

// ---------------------------------------------------------------------------
// C-PML implementation
// ---------------------------------------------------------------------------

std::vector<int32_t> cpml_wall_nodes(const RankData& part, const ConfigData& config) {
    if (!part.has_cpml)
        return {};
    const int layers[] = {config.pml_xmin, config.pml_xmax, config.pml_ymin,
                          config.pml_ymax, config.pml_zmin, config.pml_zmax};
    const double bounds[] = {config.xmin, config.xmax, config.ymin,
                             config.ymax, config.zmin, config.zmax};
    // Region numbers are not bit masks. Convert to active Cartesian axes.
    constexpr int axes[] = {0, 1, 2, 4, 3, 5, 6, 7};
    const int nodes = part.ngll * part.ngll * part.ngll;
    std::vector<int32_t> wall;
    for (int cell = 0; cell < part.n_local_cell; ++cell) {
        const int region = part.pml_region[cell];
        if (!region)
            continue;
        for (int face = 0; face < 6; ++face) {
            const int axis = face / 2;
            if (!layers[face] || !(axes[region] & (1 << axis)))
                continue;
            const double tolerance =
                8 * std::numeric_limits<Real>::epsilon() *
                std::max({1., std::abs(bounds[2 * axis]), std::abs(bounds[2 * axis + 1])});
            for (int index = cell * nodes; index < (cell + 1) * nodes; ++index)
                if (std::abs(part.coords[3 * index + axis] - bounds[face]) <= tolerance)
                    wall.push_back(part.local_cell2rank_node[index]);
        }
    }
    std::sort(wall.begin(), wall.end());
    wall.erase(std::unique(wall.begin(), wall.end()), wall.end());
    return wall;
}

void zero_wall_field(const RankData& part, std::vector<Real>& field) {
    for (auto node : part.cpml_wall_nodes)
        std::fill_n(field.begin() + 3 * node, 3, Real{0});
}

void reset_wall_memory(RankData& part) {
    if (part.cpml_wall_nodes.empty())
        return;
    std::vector<bool> fixed(part.n_rank_node);
    for (auto node : part.cpml_wall_nodes)
        fixed[node] = true;
    for (size_t index = 0; index < part.local_cell2rank_node.size(); ++index) {
        if (!fixed[part.local_cell2rank_node[index]])
            continue;
        std::fill_n(part.pml_displ_old.begin() + 3 * index, 3, Real{0});
        std::fill_n(part.pml_displ_new.begin() + 3 * index, 3, Real{0});
        std::fill_n(part.rmemory_displ.begin() + 9 * index, 9, Real{0});
    }
}

void cpml_initialize(RankData& part, int n_node) {
    if (!part.has_cpml)
        return;

    int n_local_cell = part.n_local_cell;
    size_t n_pml_node = static_cast<size_t>(n_local_cell) * n_node;

    // Allocate and zero-initialize memory state
    part.pml_displ_old.assign(n_pml_node * 3, 0.0f);
    part.pml_displ_new.assign(n_pml_node * 3, 0.0f);
    part.rmemory_displ.assign(n_pml_node * 9, 0.0f);  // 3 components × 3 directions
    part.rmemory_strain.assign(n_pml_node * CpmlStrain::MEMORY_PER_NODE,
                               0.0f);  // 27 lijk + 12 lx/ly/lz
}

void cpml_save_displ_old(RankData& part, const std::vector<sem::Real>& displacement,
                         const std::vector<sem::Real>& velocity,
                         const std::vector<sem::Real>& acceleration, sem::Real solver_dt,
                         int n_node) {
    if (!part.has_cpml)
        return;

    const int n_local_cell = part.n_local_cell;
    const sem::Real c1 = (1.0f - 2.0f * THETA) * 0.5f * solver_dt;
    const sem::Real c2 = (1.0f - THETA) * 0.5f * solver_dt * solver_dt;

    // PML_displ_old = u + c1 * v + c2 * a  (fresh computation, BEFORE predictor)
    // Matches SPECFEM3D update_displ_elastic_PML called before predictor
    // (update_displacement_scheme.f90:296)
    for (int e = 0; e < n_local_cell; ++e) {
        int region = (e < static_cast<int>(part.pml_region.size())) ? part.pml_region[e] : 0;
        if (region == 0)
            continue;

        int elem_off = e * n_node * 3;
        for (int n = 0; n < n_node; ++n) {
            int node_local = elem_off + n * 3;
            int rank_node = part.local_cell2rank_node[e * n_node + n];
            int rank_dof = rank_node * 3;

            for (int d = 0; d < 3; ++d) {
                part.pml_displ_old[node_local + d] = displacement[rank_dof + d] +
                                                     c1 * velocity[rank_dof + d] +
                                                     c2 * acceleration[rank_dof + d];
            }
        }
    }
}

void cpml_save_displ_new(RankData& part, const std::vector<sem::Real>& displacement_tilde,
                         const std::vector<sem::Real>& velocity,
                         const std::vector<sem::Real>& acceleration, sem::Real solver_dt,
                         int n_node) {
    if (!part.has_cpml)
        return;

    const int n_local_cell = part.n_local_cell;
    const sem::Real c1 = (1.0f - 2.0f * THETA) * 0.5f * solver_dt;
    const sem::Real half_dt = 0.5f * solver_dt;

    // PML_displ_new = displacement_tilde + c1 * velocity_pred
    // where velocity_pred = velocity + solver_dt/2 * acceleration (matching SPECFEM3D's
    // in-place predictor veloc += dt/2*accel).
    // No c2*acceleration term because acceleration = 0 after predictor.
    // Matches SPECFEM3D update_displ_elastic_PML called after predictor
    // (update_displacement_scheme.f90:305)
    for (int e = 0; e < n_local_cell; ++e) {
        int region = (e < static_cast<int>(part.pml_region.size())) ? part.pml_region[e] : 0;
        if (region == 0)
            continue;

        int elem_off = e * n_node * 3;
        for (int n = 0; n < n_node; ++n) {
            int node_local = elem_off + n * 3;
            int rank_node = part.local_cell2rank_node[e * n_node + n];
            int rank_dof = rank_node * 3;

            for (int d = 0; d < 3; ++d) {
                sem::Real velocity_pred =
                    velocity[rank_dof + d] + half_dt * acceleration[rank_dof + d];
                part.pml_displ_new[node_local + d] =
                    displacement_tilde[rank_dof + d] + c1 * velocity_pred;
            }
        }
    }
}

/// Update C-PML displacement memory variables (host-side).
void cpml_update_displ_memory(RankData& part, int n_node) {
    if (!part.has_cpml)
        return;

    const int n_local_cell = part.n_local_cell;

    for (int e = 0; e < n_local_cell; ++e) {
        int region = (e < static_cast<int>(part.pml_region.size())) ? part.pml_region[e] : 0;
        if (region == 0)
            continue;

        int elem_off = e * n_node;
        for (int n = 0; n < n_node; ++n) {
            int node_off = (elem_off + n) * 9;   // rmemory_displ: 9 per node
            int coef_off = (elem_off + n) * 9;   // pml_coef_alpha: 9 per node
            int displ_off = (elem_off + n) * 3;  // pml_displ: 3 per node

            // For each direction d ∈ {x, y, z}:
            //   rmemory[comp*3 + d] = coef0[d] * rmemory[comp*3 + d]
            //                        + coef1[d] * PML_displ_new[comp]
            //                        + coef2[d] * PML_displ_old[comp]
            for (int comp = 0; comp < 3; ++comp) {
                sem::Real new_val = part.pml_displ_new[displ_off + comp];
                sem::Real old_val = part.pml_displ_old[displ_off + comp];

                for (int d = 0; d < 3; ++d) {
                    int mem_idx = node_off + comp * 3 + d;
                    int coef_idx = coef_off + d * 3;  // {coef0, coef1, coef2} for direction d

                    part.rmemory_displ[mem_idx] =
                        part.pml_coef_alpha[coef_idx + 0] * part.rmemory_displ[mem_idx] +
                        part.pml_coef_alpha[coef_idx + 1] * new_val +
                        part.pml_coef_alpha[coef_idx + 2] * old_val;
                }
            }
        }
    }
}

void cpml_accel_contribution(const RankData& part,
                             const std::vector<sem::Real>& displacement_tilde,
                             const std::vector<sem::Real>& velocity,
                             const std::vector<sem::Real>& acceleration, sem::Real solver_dt,
                             const std::vector<int32_t>& local_cell2rank_node,
                             const std::vector<sem::Real>& gll_weights,
                             std::vector<sem::Real>& residual, int n_local_cell, int n_node) {
    if (!part.has_cpml)
        return;

    const int ngll = part.ngll;
    const sem::Real half_dt = 0.5f * solver_dt;

    for (int e = 0; e < n_local_cell; ++e) {
        int region = (e < static_cast<int>(part.pml_region.size())) ? part.pml_region[e] : 0;
        if (region == 0)
            continue;

        int elem_off = e * n_node;
        int elem_resid_off = elem_off * 3;  // residual: 3 per node

        for (int n = 0; n < n_node; ++n) {
            // GLL weight product w_i * w_j * w_k
            int nk = n % ngll;
            int nj = (n / ngll) % ngll;
            int ni = n / (ngll * ngll);
            sem::Real wgll = gll_weights[ni] * gll_weights[nj] * gll_weights[nk];

            int rank_node = local_cell2rank_node[elem_off + n];
            int rank_dof = rank_node * 3;

            int node_coef_off = (elem_off + n) * 5;  // abar: 5 per node
            int node_mem_off = (elem_off + n) * 9;   // rmemory: 9 per node
            // Material properties at this GLL node
            int mat_off = elem_off + n;
            sem::Real density_raw = part.density[mat_off];
            sem::Real jacobian_value = part.jacobian[mat_off];
            // Scale factor: w * ρ * J (matches SPECFEM3D pml_compute_accel_contribution)
            // The residual is later divided by mass (∝ ρ * w * J), so the net
            // acceleration contribution is just the PML term itself.
            sem::Real density_value = (density_raw > 0.0f) ? density_raw : 0.0f;

            // Coefficients Ā₁…Ā₅
            sem::Real A1 = part.pml_coef_abar[node_coef_off + 0];
            sem::Real A2 = part.pml_coef_abar[node_coef_off + 1];
            sem::Real A3 = part.pml_coef_abar[node_coef_off + 2];
            sem::Real A4 = part.pml_coef_abar[node_coef_off + 3];
            sem::Real A5 = part.pml_coef_abar[node_coef_off + 4];

            // Scale factor: w * ρ * J
            sem::Real scale = wgll * density_value * jacobian_value;

            for (int comp = 0; comp < 3; ++comp) {
                // Use PREDICTED displacement and velocity (matching SPECFEM3D
                // which modifies displ/veloc in-place during predictor)
                sem::Real displacement_pred = displacement_tilde[rank_dof + comp];
                sem::Real velocity_pred =
                    velocity[rank_dof + comp] + half_dt * acceleration[rank_dof + comp];

                // Memory variables for this component: mem[x], mem[y], mem[z]
                sem::Real mem_x = part.rmemory_displ[node_mem_off + comp * 3 + 0];
                sem::Real mem_y = part.rmemory_displ[node_mem_off + comp * 3 + 1];
                sem::Real mem_z = part.rmemory_displ[node_mem_off + comp * 3 + 2];

                sem::Real accel_pml = scale * (A1 * velocity_pred + A2 * displacement_pred +
                                               A3 * mem_x + A4 * mem_y + A5 * mem_z);

                // SPECFEM3D sign convention: accel -= PML_contribution.
                // Our residual already has a negative sign (scatter_residual
                // uses r -= sigma:gradN), so we must also SUBTRACT the PML
                // contribution to match SPECFEM3D's accel -= (force + PML).
                residual[elem_resid_off + n * 3 + comp] -= accel_pml;
            }
        }
    }
}

void cpml_update_strain_memory(RankData& part, const sem::Real* derivative_matrix,
                               const sem::Real* /*weights*/, int NGLL) {
    if (!part.has_cpml)
        return;

    const int n_local_cell = part.n_local_cell;
    const int n_node = NGLL * NGLL * NGLL;

    for (int e = 0; e < n_local_cell; ++e) {
        int region = (e < static_cast<int>(part.pml_region.size())) ? part.pml_region[e] : 0;
        if (region == 0)
            continue;

        const int elem_off = e * n_node;

        for (int n = 0; n < n_node; ++n) {
            const int i = n / (NGLL * NGLL);
            const int j = (n / NGLL) % NGLL;
            const int k = n % NGLL;

            // --- 1. Compute reference-space gradients of PML displ fields ---
            sem::Real new_dudxi[3] = {0, 0, 0};
            sem::Real new_dudeta[3] = {0, 0, 0};
            sem::Real new_dudzeta[3] = {0, 0, 0};
            sem::Real old_dudxi[3] = {0, 0, 0};
            sem::Real old_dudeta[3] = {0, 0, 0};
            sem::Real old_dudzeta[3] = {0, 0, 0};

            for (int s = 0; s < NGLL; ++s) {
                const sem::Real Di_s = derivative_matrix[i * NGLL + s];
                const sem::Real Dj_s = derivative_matrix[j * NGLL + s];
                const sem::Real Dk_s = derivative_matrix[k * NGLL + s];

                const int n_sjk = (s * NGLL + j) * NGLL + k;
                const int n_isk = (i * NGLL + s) * NGLL + k;
                const int n_ijs = (i * NGLL + j) * NGLL + s;

                const int new_sjk = (elem_off + n_sjk) * 3;
                const int new_isk = (elem_off + n_isk) * 3;
                const int new_ijs = (elem_off + n_ijs) * 3;
                const int old_sjk = (elem_off + n_sjk) * 3;
                const int old_isk = (elem_off + n_isk) * 3;
                const int old_ijs = (elem_off + n_ijs) * 3;

                for (int dir = 0; dir < 3; ++dir) {
                    // GLL derivatives annihilate constants. Subtract the center to avoid FP32
                    // cancellation.
                    const sem::Real new_center =
                        sem::single_precision
                            ? part.pml_displ_new[3 * (elem_off + (i * NGLL + j) * NGLL + k) + dir]
                            : 0;
                    new_dudxi[dir] += Di_s * (part.pml_displ_new[new_sjk + dir] - new_center);
                    new_dudeta[dir] += Dj_s * (part.pml_displ_new[new_isk + dir] - new_center);
                    new_dudzeta[dir] += Dk_s * (part.pml_displ_new[new_ijs + dir] - new_center);
                    // GLL derivatives annihilate constants. Subtract the center to avoid FP32
                    // cancellation.
                    const sem::Real old_center =
                        sem::single_precision
                            ? part.pml_displ_old[3 * (elem_off + (i * NGLL + j) * NGLL + k) + dir]
                            : 0;
                    old_dudxi[dir] += Di_s * (part.pml_displ_old[old_sjk + dir] - old_center);
                    old_dudeta[dir] += Dj_s * (part.pml_displ_old[old_isk + dir] - old_center);
                    old_dudzeta[dir] += Dk_s * (part.pml_displ_old[old_ijs + dir] - old_center);
                }
            }

            // --- 2. Transform to physical gradients ---
            const sem::Real* node_dxi_dx = &part.dxi_dx[(elem_off + n) * 9];

            sem::Real new_phys_grad[9];
            sem::Real old_phys_grad[9];
            for (int comp = 0; comp < 3; ++comp) {
                new_phys_grad[comp * 3 + 0] = new_dudxi[comp] * node_dxi_dx[0] +
                                              new_dudeta[comp] * node_dxi_dx[1] +
                                              new_dudzeta[comp] * node_dxi_dx[2];
                new_phys_grad[comp * 3 + 1] = new_dudxi[comp] * node_dxi_dx[3] +
                                              new_dudeta[comp] * node_dxi_dx[4] +
                                              new_dudzeta[comp] * node_dxi_dx[5];
                new_phys_grad[comp * 3 + 2] = new_dudxi[comp] * node_dxi_dx[6] +
                                              new_dudeta[comp] * node_dxi_dx[7] +
                                              new_dudzeta[comp] * node_dxi_dx[8];
                old_phys_grad[comp * 3 + 0] = old_dudxi[comp] * node_dxi_dx[0] +
                                              old_dudeta[comp] * node_dxi_dx[1] +
                                              old_dudzeta[comp] * node_dxi_dx[2];
                old_phys_grad[comp * 3 + 1] = old_dudxi[comp] * node_dxi_dx[3] +
                                              old_dudeta[comp] * node_dxi_dx[4] +
                                              old_dudzeta[comp] * node_dxi_dx[5];
                old_phys_grad[comp * 3 + 2] = old_dudxi[comp] * node_dxi_dx[6] +
                                              old_dudeta[comp] * node_dxi_dx[7] +
                                              old_dudzeta[comp] * node_dxi_dx[8];
            }

            // --- 3. Update strain memory with SPECFEM's mixed convolutions ---
            // For a derivative along x/y/z, the three memory slots are
            // (alpha of the other two directions, beta of the derivative
            // direction), respectively.  They are not beta_x/beta_y/beta_z
            // in slot order; the stress kernel reads the slots in this
            // SPECFEM-specific permutation.
            using namespace CpmlStrain;
            for (int grad = 0; grad < NUM_GRADIENT_COMPS; ++grad) {
                sem::Real new_grad = new_phys_grad[grad];
                sem::Real old_grad = old_phys_grad[grad];
                const int derivative_dir = grad % NUM_DERIVATIVE_DIRS;
                const int alpha_dir0 = (derivative_dir + 1) % NUM_CONV_DIRECTIONS;
                const int alpha_dir1 = (derivative_dir + 2) % NUM_CONV_DIRECTIONS;
                const int node_index = elem_off + n;
                const int alpha_base = node_index * NUM_CONV_DIRECTIONS * 3;
                const int beta_base = node_index * BETA_COEFS_PER_NODE;

                auto update_memory = [&](int memory_dir, int coefficient_base,
                                         const std::vector<sem::Real>& coefficients) {
                    const size_t mem_off = strain_memory_offset(node_index, grad, memory_dir);
                    part.rmemory_strain[mem_off] =
                        coefficients[coefficient_base + BETA_COEF0] *
                            part.rmemory_strain[mem_off] +
                        coefficients[coefficient_base + BETA_COEF1] * new_grad +
                        coefficients[coefficient_base + BETA_COEF2] * old_grad;
                };

                update_memory(alpha_dir0, alpha_base + alpha_dir0 * 3, part.pml_coef_alpha);
                update_memory(alpha_dir1, alpha_base + alpha_dir1 * 3, part.pml_coef_alpha);
                update_memory(derivative_dir, beta_base + derivative_dir * 3, part.pml_coef_beta);
            }

            // --- 3b. Update LX/LY/LZ memory with α convolution ---
            // α coefficients from pml_coef_alpha (same as for displacement memory)
            constexpr int ALPHA_COEFS_PER_DIR = 3;
            const size_t base_node = static_cast<size_t>(elem_off) + n;
            const sem::Real* alpha_base = &part.pml_coef_alpha[base_node * 9];

            // LX: alpha_x (CONV_X), gradients 4,5,7,8
            int alpha_x_off = CONV_X * ALPHA_COEFS_PER_DIR;
            sem::Real ax0 = alpha_base[alpha_x_off + 0];
            sem::Real ax1 = alpha_base[alpha_x_off + 1];
            sem::Real ax2 = alpha_base[alpha_x_off + 2];
            for (auto grad : {DUY_DY, DUY_DZ, DUZ_DY, DUZ_DZ}) {
                int slot = lx_slot_for_grad(grad);
                size_t mem_off = lx_memory_offset(base_node, slot);
                part.rmemory_strain[mem_off] = ax0 * part.rmemory_strain[mem_off] +
                                               ax1 * new_phys_grad[grad] +
                                               ax2 * old_phys_grad[grad];
            }

            // LY: alpha_y (CONV_Y), gradients 0,2,6,8
            int alpha_y_off = CONV_Y * ALPHA_COEFS_PER_DIR;
            sem::Real ay0 = alpha_base[alpha_y_off + 0];
            sem::Real ay1 = alpha_base[alpha_y_off + 1];
            sem::Real ay2 = alpha_base[alpha_y_off + 2];
            for (auto grad : {DUX_DX, DUX_DZ, DUZ_DX, DUZ_DZ}) {
                int slot = ly_slot_for_grad(grad);
                size_t mem_off = ly_memory_offset(base_node, slot);
                part.rmemory_strain[mem_off] = ay0 * part.rmemory_strain[mem_off] +
                                               ay1 * new_phys_grad[grad] +
                                               ay2 * old_phys_grad[grad];
            }

            // LZ: alpha_z (CONV_Z), gradients 0,1,3,4
            int alpha_z_off = CONV_Z * ALPHA_COEFS_PER_DIR;
            sem::Real az0 = alpha_base[alpha_z_off + 0];
            sem::Real az1 = alpha_base[alpha_z_off + 1];
            sem::Real az2 = alpha_base[alpha_z_off + 2];
            for (auto grad : {DUX_DX, DUX_DY, DUY_DX, DUY_DY}) {
                int slot = lz_slot_for_grad(grad);
                size_t mem_off = lz_memory_offset(base_node, slot);
                part.rmemory_strain[mem_off] = az0 * part.rmemory_strain[mem_off] +
                                               az1 * new_phys_grad[grad] +
                                               az2 * old_phys_grad[grad];
            }
        }
    }
}
}  // namespace sem
