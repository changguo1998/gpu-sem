// forward/share/src/cuda_step.cu
// GPU kernels for single-GPU mode: Newmark, PML, source injection, strain,
// and CG-SEM global scatter/gather.
// Keeps all state on device, no per-step H2D/D2H copies.

#include "sem/attenuation.hpp"
#include "sem/cuda_check.hpp"
#include "sem/cuda_step.hpp"
#include "sem/pml.hpp"

namespace sem {
using namespace CpmlStrain;

// =======================================================================
// Element-local kernels (legacy / backward compat)
// =======================================================================

/// GPU kernel: Newmark predictor — compute predicted displacement.
__global__ void newmark_predict_kernel(sem::Real* d_displacement_tilde,
                                       const sem::Real* d_displacement,
                                       const sem::Real* d_velocity,
                                       const sem::Real* d_acceleration, sem::Real solver_dt,
                                       sem::Real beta_factor, int n_dof) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n_dof) {
        d_displacement_tilde[i] =
            d_displacement[i] + solver_dt * d_velocity[i] + beta_factor * d_acceleration[i];
    }
}

/// GPU kernel: apply PML damping to velocity at each GLL node.
__global__ void pml_damping_kernel(sem::Real* d_velocity, const sem::Real* d_pml, int n_dof,
                                   int n_nodes) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n_dof) {
        int node = i / 3;
        if (node < n_nodes) {
            sem::Real damping_value = d_pml[node];
            if (damping_value > 0.0f) {
                d_velocity[i] -= damping_value * d_velocity[i];
            }
        }
    }
}

/// GPU kernel: inject 3D point force vector into element-local residual.
__global__ void source_injection_kernel(sem::Real* d_residual, const sem::Real* d_src_weights,
                                        sem::Real force_x, sem::Real force_y, sem::Real force_z,
                                        int n_src, int n_node, const int* d_src_elem_offsets) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n_src * n_node) {
        int si = idx / n_node;
        int n = idx % n_node;
        sem::Real weight = d_src_weights[si * n_node + n];
        if (weight != 0.0f) {
            int elem = d_src_elem_offsets[si];
            if (elem >= 0) {
                int dof_base = (elem * n_node + n) * 3;
                if (force_x != 0.0f)
                    atomicAdd(&d_residual[dof_base + 0], force_x * weight);
                if (force_y != 0.0f)
                    atomicAdd(&d_residual[dof_base + 1], force_y * weight);
                if (force_z != 0.0f)
                    atomicAdd(&d_residual[dof_base + 2], force_z * weight);
            }
        }
    }
}

/// GPU kernel: Newmark corrector — update displacement, velocity, acceleration.
__global__ void newmark_correct_kernel(sem::Real* d_displacement, sem::Real* d_velocity,
                                       sem::Real* d_acceleration, const sem::Real* d_residual,
                                       const sem::Real* d_mass, sem::Real solver_dt,
                                       sem::Real beta, sem::Real gamma, int n_dof, int n_nodes) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n_dof) {
        int node = i / 3;
        if (node < n_nodes) {
            sem::Real node_mass = d_mass[node];
            if (node_mass <= 0.0f) {
                d_acceleration[i] = 0.0f;
                return;
            }
            sem::Real acceleration_old = d_acceleration[i];
            sem::Real acceleration_new = d_residual[i] / node_mass;
            d_displacement[i] += solver_dt * d_velocity[i] +
                                 solver_dt * solver_dt *
                                     ((0.5f - beta) * acceleration_old + beta * acceleration_new);
            d_velocity[i] +=
                solver_dt * ((1.0f - gamma) * acceleration_old + gamma * acceleration_new);
            d_acceleration[i] = acceleration_new;
        }
    }
}

// =======================================================================
// Global-DOF kernels (CG-SEM assembly)
// =======================================================================

/// Scatter element-local residual → global residual.
/// Uses atomicAdd because multiple elements sharing a physical node (same
/// node_id) write concurrently to the same destination DOF.
__global__ void scatter_to_rank_kernel(const sem::Real* d_local_cell_residual,
                                       const int* d_local_cell2rank_node,
                                       sem::Real* d_rank_node_residual, int n_local_cell,
                                       int n_node) {
    size_t idx = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_local_cell) * n_node * 3;
    if (idx < total) {
        int direction = static_cast<int>(idx % 3);
        int node = static_cast<int>((idx / 3) % n_node);
        size_t elem = idx / (static_cast<size_t>(n_node) * 3);
        size_t node_id = static_cast<size_t>(d_local_cell2rank_node[elem * n_node + node]);
        atomicAdd(&d_rank_node_residual[node_id * 3 + direction], d_local_cell_residual[idx]);
    }
}

/// Gather global field → element-local.
/// One-to-one mapping, no atomics needed.
__global__ void gather_from_rank_kernel(const sem::Real* d_rank_node_field,
                                        const int* d_local_cell2rank_node, sem::Real* d_elem_field,
                                        int n_local_cell, int n_node) {
    size_t idx = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_local_cell) * n_node * 3;
    if (idx < total) {
        int direction = static_cast<int>(idx % 3);
        int node = static_cast<int>((idx / 3) % n_node);
        size_t elem = idx / (static_cast<size_t>(n_node) * 3);
        size_t node_id = static_cast<size_t>(d_local_cell2rank_node[elem * n_node + node]);
        d_elem_field[idx] = d_rank_node_field[node_id * 3 + direction];
    }
}

/// PML damping on global velocity (direct — each physical node appears once).
__global__ void pml_damping_rank_kernel(sem::Real* d_rank_node_velocity,
                                        const sem::Real* d_rank_node_damping, int n_rank_node) {
    int node_id = blockDim.x * blockIdx.x + threadIdx.x;
    if (node_id < n_rank_node) {
        sem::Real damping_value = d_rank_node_damping[node_id];
        if (damping_value > 0.0f) {
            int base = node_id * 3;
            d_rank_node_velocity[base + 0] -= damping_value * d_rank_node_velocity[base + 0];
            d_rank_node_velocity[base + 1] -= damping_value * d_rank_node_velocity[base + 1];
            d_rank_node_velocity[base + 2] -= damping_value * d_rank_node_velocity[base + 2];
        }
    }
}

/// Newmark predictor on global arrays.
__global__ void newmark_predict_rank_kernel(sem::Real* d_displacement_tilde,
                                            const sem::Real* d_displacement,
                                            const sem::Real* d_velocity,
                                            const sem::Real* d_acceleration, sem::Real solver_dt,
                                            sem::Real beta_factor, int n_rank_dof) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n_rank_dof) {
        d_displacement_tilde[i] =
            d_displacement[i] + solver_dt * d_velocity[i] + beta_factor * d_acceleration[i];
    }
}

/// Newmark corrector on global arrays. Uses per-node global mass.
__global__ void newmark_correct_rank_kernel(sem::Real* d_displacement, sem::Real* d_velocity,
                                            sem::Real* d_acceleration, const sem::Real* d_residual,
                                            const sem::Real* d_rank_node_mass, sem::Real solver_dt,
                                            sem::Real beta, sem::Real gamma, int n_rank_dof) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n_rank_dof) {
        int node_id = i / 3;
        sem::Real node_mass = d_rank_node_mass[node_id];
        if (node_mass <= 0.0f) {
            d_acceleration[i] = 0.0f;
            return;
        }
        sem::Real acceleration_old = d_acceleration[i];
        sem::Real acceleration_new = d_residual[i] / node_mass;
        d_displacement[i] +=
            solver_dt * d_velocity[i] +
            solver_dt * solver_dt * ((0.5f - beta) * acceleration_old + beta * acceleration_new);
        d_velocity[i] +=
            solver_dt * ((1.0f - gamma) * acceleration_old + gamma * acceleration_new);
        d_acceleration[i] = acceleration_new;
    }
}

// =======================================================================
// Strain computation kernels
// =======================================================================
// Host-callable wrappers
// =======================================================================

static int grid_blocks(int n, int threads_per_block = 256) {
    return (n + threads_per_block - 1) / threads_per_block;
}

__global__ void zero_wall_kernel(const int32_t* nodes, int count, Real* field) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        for (int component = 0; component < 3; ++component)
            field[3 * nodes[index] + component] = 0;
}
void cuda_zero_wall(const CudaDeviceState& state, Real* field) {
    if (!state.wall_count)
        return;
    zero_wall_kernel<<<grid_blocks(state.wall_count), 256>>>(state.d_wall_nodes, state.wall_count,
                                                             field);
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native Newmark predictor.
void cuda_newmark_predict(CudaDeviceState& state, sem::Real solver_dt, sem::Real beta) {
    sem::Real beta_factor = 0.5f * solver_dt * solver_dt * (1.0f - 2.0f * beta);
    if (state.use_global_dof) {
        int n = state.n_rank_node * 3;
        newmark_predict_rank_kernel<<<grid_blocks(n), 256>>>(
            state.d_rank_node_displacement_tilde, state.d_rank_node_displacement,
            state.d_rank_node_velocity, state.d_rank_node_acceleration, solver_dt, beta_factor, n);
    } else {
        newmark_predict_kernel<<<grid_blocks(state.n_dof), 256>>>(
            state.d_displacement_tilde, state.d_displacement, state.d_velocity,
            state.d_acceleration, solver_dt, beta_factor, state.n_dof);
    }
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native: zero the residual array before element accumulation.
void cuda_zero_residual(CudaDeviceState& state) {
    if (state.use_global_dof) {
        SEM_CUDA_CHECK(cudaMemset(state.d_local_cell_residual, 0,
                                  state.n_local_cell_dof * sizeof(sem::Real)));
    } else {
        SEM_CUDA_CHECK(cudaMemset(state.d_residual, 0, state.n_dof * sizeof(sem::Real)));
    }
}

/// GPU-native: apply C-PML damping profile to velocity on device.
void cuda_pml_damping(CudaDeviceState& state) {
    if (state.use_global_dof) {
        pml_damping_rank_kernel<<<grid_blocks(state.n_rank_node), 256>>>(
            state.d_rank_node_velocity, state.d_rank_node_damping, state.n_rank_node);
    } else {
        pml_damping_kernel<<<grid_blocks(state.n_dof), 256>>>(state.d_velocity, state.d_pml,
                                                              state.n_dof, state.n_total_nodes);
    }
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native: launch source injection kernel.
void cuda_source_injection(CudaDeviceState& state, sem::Real force_x, sem::Real force_y,
                           sem::Real force_z, int n_src_cell) {
    if ((force_x == 0.0f && force_y == 0.0f && force_z == 0.0f) || n_src_cell == 0 ||
        state.d_src_weights == nullptr)
        return;

    int block = 256;
    int total_threads = n_src_cell * state.n_node;
    int grid = (total_threads + block - 1) / block;

    // Source always injects into element-local residual
    // (with global DOF: local_cell_residual → scatter_to_rank later)
    sem::Real* d_target = state.use_global_dof ? state.d_local_cell_residual : state.d_residual;
    source_injection_kernel<<<grid, block>>>(d_target, state.d_src_weights, force_x, force_y,
                                             force_z, n_src_cell, state.n_node,
                                             state.d_src_elem_offsets);
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native: launch Newmark corrector kernel.
void cuda_newmark_correct(CudaDeviceState& state, sem::Real solver_dt, sem::Real beta,
                          sem::Real gamma) {
    if (state.use_global_dof) {
        int n = state.n_rank_node * 3;
        newmark_correct_rank_kernel<<<grid_blocks(n), 256>>>(
            state.d_rank_node_displacement, state.d_rank_node_velocity,
            state.d_rank_node_acceleration, state.d_rank_node_residual, state.d_rank_node_mass,
            solver_dt, beta, gamma, n);
    } else {
        newmark_correct_kernel<<<grid_blocks(state.n_dof), 256>>>(
            state.d_displacement, state.d_velocity, state.d_acceleration, state.d_residual,
            state.d_mass, solver_dt, beta, gamma, state.n_dof, state.n_total_nodes);
    }
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native: copy displacement/velocity/acceleration state to host.
void cuda_copy_state_to_host(const CudaDeviceState& state, std::vector<sem::Real>& h_displacement,
                             std::vector<sem::Real>& h_velocity,
                             std::vector<sem::Real>& h_acceleration) {
    if (state.use_global_dof) {
        int n = state.n_rank_node * 3;
        SEM_CUDA_CHECK(cudaMemcpy(h_displacement.data(), state.d_rank_node_displacement,
                                  n * sizeof(sem::Real), cudaMemcpyDeviceToHost));
        SEM_CUDA_CHECK(cudaMemcpy(h_velocity.data(), state.d_rank_node_velocity,
                                  n * sizeof(sem::Real), cudaMemcpyDeviceToHost));
        SEM_CUDA_CHECK(cudaMemcpy(h_acceleration.data(), state.d_rank_node_acceleration,
                                  n * sizeof(sem::Real), cudaMemcpyDeviceToHost));
    } else {
        SEM_CUDA_CHECK(cudaMemcpy(h_displacement.data(), state.d_displacement,
                                  state.n_dof * sizeof(sem::Real), cudaMemcpyDeviceToHost));
        SEM_CUDA_CHECK(cudaMemcpy(h_velocity.data(), state.d_velocity,
                                  state.n_dof * sizeof(sem::Real), cudaMemcpyDeviceToHost));
        SEM_CUDA_CHECK(cudaMemcpy(h_acceleration.data(), state.d_acceleration,
                                  state.n_dof * sizeof(sem::Real), cudaMemcpyDeviceToHost));
    }
}

void cuda_copy_displacement_to_host(const CudaDeviceState& state,
                                    std::vector<sem::Real>& h_displacement) {
    const size_t bytes = (state.use_global_dof ? static_cast<size_t>(state.n_rank_node) * 3
                                               : static_cast<size_t>(state.n_dof)) *
                         sizeof(sem::Real);
    const sem::Real* src =
        state.use_global_dof ? state.d_rank_node_displacement : state.d_displacement;
    SEM_CUDA_CHECK(cudaMemcpy(h_displacement.data(), src, bytes, cudaMemcpyDeviceToHost));
}

void cuda_copy_velocity_to_host(const CudaDeviceState& state, std::vector<sem::Real>& h_velocity) {
    const size_t bytes = (state.use_global_dof ? static_cast<size_t>(state.n_rank_node) * 3
                                               : static_cast<size_t>(state.n_dof)) *
                         sizeof(sem::Real);
    const sem::Real* src = state.use_global_dof ? state.d_rank_node_velocity : state.d_velocity;
    SEM_CUDA_CHECK(cudaMemcpy(h_velocity.data(), src, bytes, cudaMemcpyDeviceToHost));
}

void cuda_copy_acceleration_to_host(const CudaDeviceState& state,
                                    std::vector<sem::Real>& h_acceleration) {
    const size_t bytes = (state.use_global_dof ? static_cast<size_t>(state.n_rank_node) * 3
                                               : static_cast<size_t>(state.n_dof)) *
                         sizeof(sem::Real);
    const sem::Real* src =
        state.use_global_dof ? state.d_rank_node_acceleration : state.d_acceleration;
    SEM_CUDA_CHECK(cudaMemcpy(h_acceleration.data(), src, bytes, cudaMemcpyDeviceToHost));
}

// -----------------------------------------------------------------------
// GPU-native station sampling kernels
// -----------------------------------------------------------------------

__global__ void station_interp_vector_kernel(const sem::Real* d_rank_node_field,
                                             const int* d_local_cell2rank_node,
                                             const int32_t* d_cells, const sem::Real* d_weights,
                                             sem::Real* d_out, int n_entries, int n_node) {
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= n_entries)
        return;
    const size_t map_base = static_cast<size_t>(d_cells[entry]) * static_cast<size_t>(n_node);
    const sem::Real* w = d_weights + static_cast<size_t>(entry) * static_cast<size_t>(n_node);
    double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
    for (int n = 0; n < n_node; ++n) {
        const double weight = static_cast<double>(w[n]);
        const size_t dof = static_cast<size_t>(d_local_cell2rank_node[map_base + n]) * 3;
        sum0 += weight * static_cast<double>(d_rank_node_field[dof + 0]);
        sum1 += weight * static_cast<double>(d_rank_node_field[dof + 1]);
        sum2 += weight * static_cast<double>(d_rank_node_field[dof + 2]);
    }
    d_out[entry * 3 + 0] = static_cast<sem::Real>(sum0);
    d_out[entry * 3 + 1] = static_cast<sem::Real>(sum1);
    d_out[entry * 3 + 2] = static_cast<sem::Real>(sum2);
}

__global__ void station_element_fields_kernel(
    const sem::Real* d_rank_node_displacement, const int* d_local_cell2rank_node,
    const int32_t* d_cells, const sem::Real* d_basis_weights, const sem::Real* d_grad_weights,
    const sem::Real* d_lambda, const sem::Real* d_mu, const int32_t* d_pml_region,
    const sem::Real* d_rmemory_sls, bool has_attenuation, sem::Real* d_strain_out,
    sem::Real* d_stress_out, sem::Real* d_rotation_out, sem::Real* d_divergence_out,
    sem::Real* d_pressure_out, int n_entries, int n_node) {
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= n_entries)
        return;
    const int32_t local_cell = d_cells[entry];
    const size_t map_base = static_cast<size_t>(local_cell) * static_cast<size_t>(n_node);
    const size_t ref_dof = static_cast<size_t>(d_local_cell2rank_node[map_base]) * 3;
    const double u_ref0 = static_cast<double>(d_rank_node_displacement[ref_dof + 0]);
    const double u_ref1 = static_cast<double>(d_rank_node_displacement[ref_dof + 1]);
    const double u_ref2 = static_cast<double>(d_rank_node_displacement[ref_dof + 2]);
    const sem::Real* gw =
        d_grad_weights + static_cast<size_t>(entry) * static_cast<size_t>(n_node) * 3;

    double du_dx[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (int n = 0; n < n_node; ++n) {
        const size_t dof = static_cast<size_t>(d_local_cell2rank_node[map_base + n]) * 3;
        const double ux = static_cast<double>(d_rank_node_displacement[dof + 0]) - u_ref0;
        const double uy = static_cast<double>(d_rank_node_displacement[dof + 1]) - u_ref1;
        const double uz = static_cast<double>(d_rank_node_displacement[dof + 2]) - u_ref2;
        const double gx = static_cast<double>(gw[n * 3 + 0]);
        const double gy = static_cast<double>(gw[n * 3 + 1]);
        const double gz = static_cast<double>(gw[n * 3 + 2]);
        du_dx[0][0] += ux * gx;
        du_dx[0][1] += ux * gy;
        du_dx[0][2] += ux * gz;
        du_dx[1][0] += uy * gx;
        du_dx[1][1] += uy * gy;
        du_dx[1][2] += uy * gz;
        du_dx[2][0] += uz * gx;
        du_dx[2][1] += uz * gy;
        du_dx[2][2] += uz * gz;
    }

    const double divergence = du_dx[0][0] + du_dx[1][1] + du_dx[2][2];
    const double strain_voigt[6] = {
        du_dx[0][0],
        du_dx[1][1],
        du_dx[2][2],
        0.5 * (du_dx[0][1] + du_dx[1][0]),
        0.5 * (du_dx[0][2] + du_dx[2][0]),
        0.5 * (du_dx[1][2] + du_dx[2][1]),
    };

    if (d_strain_out != nullptr) {
        d_strain_out[entry * 6 + 0] = static_cast<sem::Real>(strain_voigt[0]);
        d_strain_out[entry * 6 + 1] = static_cast<sem::Real>(strain_voigt[1]);
        d_strain_out[entry * 6 + 2] = static_cast<sem::Real>(strain_voigt[2]);
        d_strain_out[entry * 6 + 3] = static_cast<sem::Real>(strain_voigt[3]);
        d_strain_out[entry * 6 + 4] = static_cast<sem::Real>(strain_voigt[4]);
        d_strain_out[entry * 6 + 5] = static_cast<sem::Real>(strain_voigt[5]);
    }
    if (d_rotation_out != nullptr) {
        d_rotation_out[entry * 3 + 0] = static_cast<sem::Real>(0.5 * (du_dx[2][1] - du_dx[1][2]));
        d_rotation_out[entry * 3 + 1] = static_cast<sem::Real>(0.5 * (du_dx[0][2] - du_dx[2][0]));
        d_rotation_out[entry * 3 + 2] = static_cast<sem::Real>(0.5 * (du_dx[1][0] - du_dx[0][1]));
    }
    if (d_divergence_out != nullptr) {
        d_divergence_out[entry] = static_cast<sem::Real>(divergence);
    }

    if (d_stress_out != nullptr || d_pressure_out != nullptr) {
        const sem::Real* bw =
            d_basis_weights + static_cast<size_t>(entry) * static_cast<size_t>(n_node);
        double lambda_val = 0.0;
        double mu_val = 0.0;
        for (int n = 0; n < n_node; ++n) {
            const double weight = static_cast<double>(bw[n]);
            lambda_val += weight * static_cast<double>(d_lambda[map_base + n]);
            mu_val += weight * static_cast<double>(d_mu[map_base + n]);
        }
        double stress_voigt[6] = {
            lambda_val * divergence + 2.0 * mu_val * strain_voigt[0],
            lambda_val * divergence + 2.0 * mu_val * strain_voigt[1],
            lambda_val * divergence + 2.0 * mu_val * strain_voigt[2],
            2.0 * mu_val * strain_voigt[3],
            2.0 * mu_val * strain_voigt[4],
            2.0 * mu_val * strain_voigt[5],
        };
        const bool is_pml_cell = (d_pml_region != nullptr && d_pml_region[local_cell] != 0);
        if (has_attenuation && d_rmemory_sls != nullptr && !is_pml_cell) {
            double memory_sum[SLS::VOIGT_COMPONENTS] = {};
            for (int n = 0; n < n_node; ++n) {
                const double weight = static_cast<double>(bw[n]);
                const size_t node_idx = map_base + static_cast<size_t>(n);
                for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
                    for (int comp = 0; comp < SLS::VOIGT_COMPONENTS; ++comp) {
                        memory_sum[comp] +=
                            weight *
                            static_cast<double>(
                                d_rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, comp)]);
                    }
                }
            }
            stress_voigt[0] -= memory_sum[SLS::DEVIATORIC_XX] + memory_sum[SLS::TRACE];
            stress_voigt[1] -= memory_sum[SLS::DEVIATORIC_YY] + memory_sum[SLS::TRACE];
            stress_voigt[2] += memory_sum[SLS::DEVIATORIC_XX] + memory_sum[SLS::DEVIATORIC_YY] -
                               memory_sum[SLS::TRACE];
            stress_voigt[3] -= memory_sum[SLS::XY];
            stress_voigt[4] -= memory_sum[SLS::XZ];
            stress_voigt[5] -= memory_sum[SLS::YZ];
        }
        if (d_stress_out != nullptr) {
            d_stress_out[entry * 6 + 0] = static_cast<sem::Real>(stress_voigt[0]);
            d_stress_out[entry * 6 + 1] = static_cast<sem::Real>(stress_voigt[1]);
            d_stress_out[entry * 6 + 2] = static_cast<sem::Real>(stress_voigt[2]);
            d_stress_out[entry * 6 + 3] = static_cast<sem::Real>(stress_voigt[3]);
            d_stress_out[entry * 6 + 4] = static_cast<sem::Real>(stress_voigt[4]);
            d_stress_out[entry * 6 + 5] = static_cast<sem::Real>(stress_voigt[5]);
        }
        if (d_pressure_out != nullptr) {
            d_pressure_out[entry] = static_cast<sem::Real>(
                -(stress_voigt[0] + stress_voigt[1] + stress_voigt[2]) / 3.0);
        }
    }
}

void cuda_upload_station_data(CudaDeviceState& state, const StationRecorder& recorder) {
    if (!state.allocated)
        return;
    state.n_station_cont = recorder.local_continuous_count();
    state.n_station_strain = recorder.local_strain_count();
    const auto& fields = recorder.settings().fields;

    auto upload = [](auto*& d_ptr, const auto& host_vec) {
        if (host_vec.empty())
            return;
        const size_t bytes = host_vec.size() * sizeof(host_vec[0]);
        SEM_CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
        SEM_CUDA_CHECK(cudaMemcpy(d_ptr, host_vec.data(), bytes, cudaMemcpyHostToDevice));
    };

    if (state.n_station_cont > 0 && fields.any_nodal()) {
        upload(state.d_station_cont_cells, recorder.local_continuous_cells());
        upload(state.d_station_cont_weights, recorder.local_continuous_weights());
        const size_t vec_bytes = static_cast<size_t>(state.n_station_cont) * 3 * sizeof(sem::Real);
        if (fields.displacement)
            SEM_CUDA_CHECK(cudaMalloc(&state.d_station_disp_out, vec_bytes));
        if (fields.velocity)
            SEM_CUDA_CHECK(cudaMalloc(&state.d_station_vel_out, vec_bytes));
        if (fields.acceleration)
            SEM_CUDA_CHECK(cudaMalloc(&state.d_station_acc_out, vec_bytes));
    }

    if (state.n_station_strain > 0 && fields.any_element_local()) {
        upload(state.d_station_strain_cells, recorder.local_strain_cells());
        upload(state.d_station_strain_grad_weights, recorder.local_strain_grad_weights());
        if (fields.needs_constitutive())
            upload(state.d_station_strain_weights, recorder.local_strain_weights());
        const size_t count = static_cast<size_t>(state.n_station_strain);
        if (fields.strain)
            SEM_CUDA_CHECK(cudaMalloc(&state.d_station_strain_out, count * 6 * sizeof(sem::Real)));
        if (fields.stress)
            SEM_CUDA_CHECK(cudaMalloc(&state.d_station_stress_out, count * 6 * sizeof(sem::Real)));
        if (fields.rotation)
            SEM_CUDA_CHECK(
                cudaMalloc(&state.d_station_rotation_out, count * 3 * sizeof(sem::Real)));
        if (fields.divergence)
            SEM_CUDA_CHECK(cudaMalloc(&state.d_station_divergence_out, count * sizeof(sem::Real)));
        if (fields.pressure)
            SEM_CUDA_CHECK(cudaMalloc(&state.d_station_pressure_out, count * sizeof(sem::Real)));
    }
}

void cuda_sample_stations(const CudaDeviceState& state, const OutputFieldMask& fields,
                          StationSampleBatch& batch) {
    if (!state.allocated || !state.use_global_dof)
        return;

    if (state.n_station_cont > 0) {
        const int blocks = grid_blocks(state.n_station_cont, 128);
        const size_t count = static_cast<size_t>(state.n_station_cont) * 3;
        const size_t bytes = count * sizeof(sem::Real);
        if (fields.displacement && state.d_station_disp_out != nullptr) {
            batch.displacement.resize(count);
            station_interp_vector_kernel<<<blocks, 128>>>(
                state.d_rank_node_displacement, state.d_local_cell2rank_node,
                state.d_station_cont_cells, state.d_station_cont_weights, state.d_station_disp_out,
                state.n_station_cont, state.n_node);
            SEM_CUDA_CHECK(cudaGetLastError());
            SEM_CUDA_CHECK(cudaMemcpy(batch.displacement.data(), state.d_station_disp_out, bytes,
                                      cudaMemcpyDeviceToHost));
        }
        if (fields.velocity && state.d_station_vel_out != nullptr) {
            batch.velocity.resize(count);
            station_interp_vector_kernel<<<blocks, 128>>>(
                state.d_rank_node_velocity, state.d_local_cell2rank_node,
                state.d_station_cont_cells, state.d_station_cont_weights, state.d_station_vel_out,
                state.n_station_cont, state.n_node);
            SEM_CUDA_CHECK(cudaGetLastError());
            SEM_CUDA_CHECK(cudaMemcpy(batch.velocity.data(), state.d_station_vel_out, bytes,
                                      cudaMemcpyDeviceToHost));
        }
        if (fields.acceleration && state.d_station_acc_out != nullptr) {
            batch.acceleration.resize(count);
            station_interp_vector_kernel<<<blocks, 128>>>(
                state.d_rank_node_acceleration, state.d_local_cell2rank_node,
                state.d_station_cont_cells, state.d_station_cont_weights, state.d_station_acc_out,
                state.n_station_cont, state.n_node);
            SEM_CUDA_CHECK(cudaGetLastError());
            SEM_CUDA_CHECK(cudaMemcpy(batch.acceleration.data(), state.d_station_acc_out, bytes,
                                      cudaMemcpyDeviceToHost));
        }
    }

    if (state.n_station_strain > 0 && fields.any_element_local()) {
        const int blocks = grid_blocks(state.n_station_strain, 128);
        const size_t n_entries = static_cast<size_t>(state.n_station_strain);
        station_element_fields_kernel<<<blocks, 128>>>(
            state.d_rank_node_displacement, state.d_local_cell2rank_node,
            state.d_station_strain_cells, state.d_station_strain_weights,
            state.d_station_strain_grad_weights, state.d_lambda_, state.d_mu_,
            state.has_cpml ? state.d_pml_region : nullptr,
            state.has_attenuation ? state.d_rmemory_sls : nullptr, state.has_attenuation,
            fields.strain ? state.d_station_strain_out : nullptr,
            fields.stress ? state.d_station_stress_out : nullptr,
            fields.rotation ? state.d_station_rotation_out : nullptr,
            fields.divergence ? state.d_station_divergence_out : nullptr,
            fields.pressure ? state.d_station_pressure_out : nullptr, state.n_station_strain,
            state.n_node);
        SEM_CUDA_CHECK(cudaGetLastError());

        auto download = [&](bool enabled, sem::Real* d_ptr, size_t ncomp,
                            std::vector<sem::Real>& host_out) {
            if (!enabled || d_ptr == nullptr)
                return;
            host_out.resize(n_entries * ncomp);
            SEM_CUDA_CHECK(cudaMemcpy(host_out.data(), d_ptr,
                                      n_entries * ncomp * sizeof(sem::Real),
                                      cudaMemcpyDeviceToHost));
        };
        download(fields.strain, state.d_station_strain_out, 6, batch.strain);
        download(fields.stress, state.d_station_stress_out, 6, batch.stress);
        download(fields.rotation, state.d_station_rotation_out, 3, batch.rotation);
        download(fields.divergence, state.d_station_divergence_out, 1, batch.divergence);
        download(fields.pressure, state.d_station_pressure_out, 1, batch.pressure);
    }
}

void cuda_copy_state_from_host(CudaDeviceState& state,
                               const std::vector<sem::Real>& h_displacement,
                               const std::vector<sem::Real>& h_velocity,
                               const std::vector<sem::Real>& h_acceleration) {
    if (state.use_global_dof) {
        const size_t bytes = static_cast<size_t>(state.n_rank_node) * 3 * sizeof(sem::Real);
        SEM_CUDA_CHECK(cudaMemcpy(state.d_rank_node_displacement, h_displacement.data(), bytes,
                                  cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(state.d_rank_node_velocity, h_velocity.data(), bytes,
                                  cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(state.d_rank_node_acceleration, h_acceleration.data(), bytes,
                                  cudaMemcpyHostToDevice));
    } else {
        const size_t bytes = static_cast<size_t>(state.n_dof) * sizeof(sem::Real);
        SEM_CUDA_CHECK(cudaMemcpy(state.d_displacement, h_displacement.data(), bytes,
                                  cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(
            cudaMemcpy(state.d_velocity, h_velocity.data(), bytes, cudaMemcpyHostToDevice));
        SEM_CUDA_CHECK(cudaMemcpy(state.d_acceleration, h_acceleration.data(), bytes,
                                  cudaMemcpyHostToDevice));
    }
}

void cuda_copy_damping_from_host(CudaDeviceState& state,
                                 const std::vector<sem::Real>& h_pml_damping) {
    if (h_pml_damping.empty() || !state.allocated)
        return;
    if (state.use_global_dof && state.d_rank_node_damping != nullptr) {
        SEM_CUDA_CHECK(cudaMemcpy(state.d_rank_node_damping, h_pml_damping.data(),
                                  h_pml_damping.size() * sizeof(sem::Real),
                                  cudaMemcpyHostToDevice));
    } else if (!state.use_global_dof && state.d_pml != nullptr) {
        SEM_CUDA_CHECK(cudaMemcpy(state.d_pml, h_pml_damping.data(),
                                  h_pml_damping.size() * sizeof(sem::Real),
                                  cudaMemcpyHostToDevice));
    }
}

// =======================================================================
// CG-SEM global scatter/gather host wrappers
// =======================================================================

void cuda_scatter_to_rank(CudaDeviceState& state) {
    // Zero global residual before accumulation (mirrors CPU scatter_to_rank
    // which std::fill(rank_node_residual, 0) before += ). Without this, the
    // atomicAdd accumulates across timesteps -> unbounded growth -> explosion.
    SEM_CUDA_CHECK(
        cudaMemset(state.d_rank_node_residual, 0, state.n_rank_node * 3 * sizeof(sem::Real)));
    scatter_to_rank_kernel<<<grid_blocks(state.n_local_cell_dof), 256>>>(
        state.d_local_cell_residual, state.d_local_cell2rank_node, state.d_rank_node_residual,
        state.n_local_cell, state.n_node);
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native CG-SEM gather: rank_node → local_cell displacement.
void cuda_gather_from_rank(CudaDeviceState& state) {
    gather_from_rank_kernel<<<grid_blocks(state.n_local_cell_dof), 256>>>(
        state.d_rank_node_displacement, state.d_local_cell2rank_node,
        state.d_local_cell_displacement, state.n_local_cell, state.n_node);
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// Gather predicted displacement (displacement_tilde) for the element kernel.
void cuda_gather_predicted(CudaDeviceState& state) {
    gather_from_rank_kernel<<<grid_blocks(state.n_local_cell_dof), 256>>>(
        state.d_rank_node_displacement_tilde, state.d_local_cell2rank_node,
        state.d_local_cell_displacement, state.n_local_cell, state.n_node);
    SEM_CUDA_CHECK(cudaGetLastError());
}

// =======================================================================
// MPI exchange staging (host-staged D2H/H2D for multi-rank CG-SEM)
// =======================================================================
// These copy state vectors device↔host so solver.cpp can run exchange_halo
// (MPI) on host buffers. For single-GPU (SEM_NO_MPI) exchange_halo is a no-op,
// and exchange_patterns is empty, so these are never called.

void cuda_copy_predicted_displacement_to_host(const CudaDeviceState& state, sem::Real* host_buf) {
    SEM_CUDA_CHECK(cudaMemcpy(host_buf, state.d_rank_node_displacement_tilde,
                              state.n_rank_node * 3 * sizeof(sem::Real), cudaMemcpyDeviceToHost));
}

/// Copy predicted displacement from host to device for element kernel.
void cuda_copy_predicted_displacement_from_host(CudaDeviceState& state,
                                                const sem::Real* host_buf) {
    SEM_CUDA_CHECK(cudaMemcpy(state.d_rank_node_displacement_tilde, host_buf,
                              state.n_rank_node * 3 * sizeof(sem::Real), cudaMemcpyHostToDevice));
}

/// Copy element residual from device to host after kernel completes.
void cuda_copy_residual_to_host(const CudaDeviceState& state, sem::Real* host_buf) {
    if (state.use_global_dof) {
        SEM_CUDA_CHECK(cudaMemcpy(host_buf, state.d_rank_node_residual,
                                  state.n_rank_node * 3 * sizeof(sem::Real),
                                  cudaMemcpyDeviceToHost));
    } else {
        SEM_CUDA_CHECK(cudaMemcpy(host_buf, state.d_residual, state.n_dof * sizeof(sem::Real),
                                  cudaMemcpyDeviceToHost));
    }
}

/// Copy element residual from host to device (pre-kernel init).
void cuda_copy_residual_from_host(CudaDeviceState& state, const sem::Real* host_buf) {
    if (state.use_global_dof) {
        SEM_CUDA_CHECK(cudaMemcpy(state.d_rank_node_residual, host_buf,
                                  state.n_rank_node * 3 * sizeof(sem::Real),
                                  cudaMemcpyHostToDevice));
    } else {
        SEM_CUDA_CHECK(cudaMemcpy(state.d_residual, host_buf, state.n_dof * sizeof(sem::Real),
                                  cudaMemcpyHostToDevice));
    }
}

// =======================================================================
// C-PML kernels and wrappers
// =======================================================================

// Per-node update of PML displacement fields.
// Each thread processes one GLL node in one PML element.
__global__ void cpml_displ_fields_kernel(sem::Real* d_displ_new, sem::Real* d_displ_old,
                                         const sem::Real* d_rank_node_displacement,
                                         const sem::Real* d_rank_node_displacement_tilde,
                                         const sem::Real* d_rank_node_velocity,
                                         const sem::Real* d_rank_node_acceleration,
                                         const int* d_local_cell2rank_node,
                                         const int32_t* d_pml_region, int n_local_cell, int n_node,
                                         sem::Real c1, sem::Real c2, sem::Real half_dt) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_local_cell * n_node)
        return;

    int e = idx / n_node;
    if (d_pml_region[e] == 0)
        return;

    int elem_off = idx * 3;  // 3 DOFs per node
    int rank_node = d_local_cell2rank_node[idx];
    int rank_dof = rank_node * 3;

    // Match the two CPU-side updates around the Newmark predictor.
    for (int d = 0; d < 3; ++d) {
        sem::Real velocity = d_rank_node_velocity[rank_dof + d];
        sem::Real acceleration = d_rank_node_acceleration[rank_dof + d];
        d_displ_old[elem_off + d] =
            d_rank_node_displacement[rank_dof + d] + c1 * velocity + c2 * acceleration;
        sem::Real predicted_velocity = velocity + half_dt * acceleration;
        d_displ_new[elem_off + d] =
            d_rank_node_displacement_tilde[rank_dof + d] + c1 * predicted_velocity;
    }
}

// Per-node update of displacement memory (α-convolution).
__global__ void cpml_displ_memory_kernel(
    sem::Real* d_rmemory_displ, const sem::Real* d_pml_displ_new, const sem::Real* d_pml_displ_old,
    const sem::Real* d_pml_coef_alpha, const int32_t* d_pml_region, int n_local_cell, int n_node) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_local_cell * n_node)
        return;

    int e = idx / n_node;
    if (d_pml_region[e] == 0)
        return;

    int elem_off = idx;
    int node_mem_off = elem_off * 9;
    int coef_off = elem_off * 9;
    int displ_off = elem_off * 3;

    for (int comp = 0; comp < 3; ++comp) {
        sem::Real new_val = d_pml_displ_new[displ_off + comp];
        sem::Real old_val = d_pml_displ_old[displ_off + comp];
        for (int d = 0; d < 3; ++d) {
            int mem_idx = node_mem_off + comp * 3 + d;
            int coef_idx = coef_off + d * 3;
            d_rmemory_displ[mem_idx] = d_pml_coef_alpha[coef_idx + 0] * d_rmemory_displ[mem_idx] +
                                       d_pml_coef_alpha[coef_idx + 1] * new_val +
                                       d_pml_coef_alpha[coef_idx + 2] * old_val;
        }
    }
}

// Per-node update of strain memory (β-convolution).
// Computes reference-space gradients via diff ops on PML displ fields,
// transforms to physical gradients, then updates rmemory_strain.
__global__ void cpml_strain_memory_kernel(
    sem::Real* d_rmemory_strain, const sem::Real* d_pml_displ_new,
    const sem::Real* d_pml_displ_old, const sem::Real* d_pml_coef_beta,
    const sem::Real* d_pml_coef_alpha, const int32_t* d_pml_region,
    const sem::Real* d_derivative_matrix, const sem::Real* dxi_dx, int ngll, int n_local_cell,
    int n_node) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_local_cell * n_node)
        return;

    int elem = idx / n_node;
    if (d_pml_region[elem] == 0)
        return;

    int n = idx % n_node;
    int elem_off = elem * n_node;
    int i = n / (ngll * ngll);
    int j = (n / ngll) % ngll;
    int k = n % ngll;

    // --- 1. Compute reference-space gradients ---
    sem::Real new_dudxi[3] = {0, 0, 0};
    sem::Real new_dudeta[3] = {0, 0, 0};
    sem::Real new_dudzeta[3] = {0, 0, 0};
    sem::Real old_dudxi[3] = {0, 0, 0};
    sem::Real old_dudeta[3] = {0, 0, 0};
    sem::Real old_dudzeta[3] = {0, 0, 0};

    for (int s = 0; s < ngll; ++s) {
        sem::Real Di_s = d_derivative_matrix[i * ngll + s];
        sem::Real Dj_s = d_derivative_matrix[j * ngll + s];
        sem::Real Dk_s = d_derivative_matrix[k * ngll + s];

        int n_sjk = (s * ngll + j) * ngll + k;
        int n_isk = (i * ngll + s) * ngll + k;
        int n_ijs = (i * ngll + j) * ngll + s;

        int new_sjk = (elem_off + n_sjk) * 3;
        int new_isk = (elem_off + n_isk) * 3;
        int new_ijs = (elem_off + n_ijs) * 3;
        int old_sjk = (elem_off + n_sjk) * 3;
        int old_isk = (elem_off + n_isk) * 3;
        int old_ijs = (elem_off + n_ijs) * 3;

        for (int dir = 0; dir < 3; ++dir) {
            // GLL derivatives annihilate constants. Subtract the center to avoid FP32
            // cancellation.
            const sem::Real new_center =
                sem::single_precision
                    ? d_pml_displ_new[3 * (elem_off + (i * ngll + j) * ngll + k) + dir]
                    : 0;
            new_dudxi[dir] += Di_s * (d_pml_displ_new[new_sjk + dir] - new_center);
            new_dudeta[dir] += Dj_s * (d_pml_displ_new[new_isk + dir] - new_center);
            new_dudzeta[dir] += Dk_s * (d_pml_displ_new[new_ijs + dir] - new_center);
            // GLL derivatives annihilate constants. Subtract the center to avoid FP32
            // cancellation.
            const sem::Real old_center =
                sem::single_precision
                    ? d_pml_displ_old[3 * (elem_off + (i * ngll + j) * ngll + k) + dir]
                    : 0;
            old_dudxi[dir] += Di_s * (d_pml_displ_old[old_sjk + dir] - old_center);
            old_dudeta[dir] += Dj_s * (d_pml_displ_old[old_isk + dir] - old_center);
            old_dudzeta[dir] += Dk_s * (d_pml_displ_old[old_ijs + dir] - old_center);
        }
    }

    // --- 2. Transform to physical gradients ---
    const sem::Real* dd = &dxi_dx[(elem_off + n) * 9];
    sem::Real new_phys_grad[NUM_GRADIENT_COMPS];
    sem::Real old_phys_grad[NUM_GRADIENT_COMPS];

    for (int comp = 0; comp < 3; ++comp) {
        int c3 = comp * 3;
        new_phys_grad[c3 + 0] =
            new_dudxi[comp] * dd[0] + new_dudeta[comp] * dd[1] + new_dudzeta[comp] * dd[2];
        new_phys_grad[c3 + 1] =
            new_dudxi[comp] * dd[3] + new_dudeta[comp] * dd[4] + new_dudzeta[comp] * dd[5];
        new_phys_grad[c3 + 2] =
            new_dudxi[comp] * dd[6] + new_dudeta[comp] * dd[7] + new_dudzeta[comp] * dd[8];
        old_phys_grad[c3 + 0] =
            old_dudxi[comp] * dd[0] + old_dudeta[comp] * dd[1] + old_dudzeta[comp] * dd[2];
        old_phys_grad[c3 + 1] =
            old_dudxi[comp] * dd[3] + old_dudeta[comp] * dd[4] + old_dudzeta[comp] * dd[5];
        old_phys_grad[c3 + 2] =
            old_dudxi[comp] * dd[6] + old_dudeta[comp] * dd[7] + old_dudzeta[comp] * dd[8];
    }

    // --- 3. Update strain memory with SPECFEM's mixed convolutions ---
    // For a derivative along x/y/z, the three memory slots are
    // (alpha of the other two directions, beta of the derivative direction).
    for (int grad = 0; grad < NUM_GRADIENT_COMPS; ++grad) {
        sem::Real new_g = new_phys_grad[grad];
        sem::Real old_g = old_phys_grad[grad];
        int derivative_dir = grad % NUM_DERIVATIVE_DIRS;
        int alpha_dir0 = (derivative_dir + 1) % NUM_CONV_DIRECTIONS;
        int alpha_dir1 = (derivative_dir + 2) % NUM_CONV_DIRECTIONS;
        int node_index = elem_off + n;
        int alpha_base = node_index * NUM_CONV_DIRECTIONS * 3;
        int beta_base = node_index * BETA_COEFS_PER_NODE;

        size_t mem_off = strain_memory_offset(node_index, grad, alpha_dir0);
        int coefficient_base = alpha_base + alpha_dir0 * 3;
        d_rmemory_strain[mem_off] =
            d_pml_coef_alpha[coefficient_base + BETA_COEF0] * d_rmemory_strain[mem_off] +
            d_pml_coef_alpha[coefficient_base + BETA_COEF1] * new_g +
            d_pml_coef_alpha[coefficient_base + BETA_COEF2] * old_g;

        mem_off = strain_memory_offset(node_index, grad, alpha_dir1);
        coefficient_base = alpha_base + alpha_dir1 * 3;
        d_rmemory_strain[mem_off] =
            d_pml_coef_alpha[coefficient_base + BETA_COEF0] * d_rmemory_strain[mem_off] +
            d_pml_coef_alpha[coefficient_base + BETA_COEF1] * new_g +
            d_pml_coef_alpha[coefficient_base + BETA_COEF2] * old_g;

        mem_off = strain_memory_offset(node_index, grad, derivative_dir);
        coefficient_base = beta_base + derivative_dir * 3;
        d_rmemory_strain[mem_off] =
            d_pml_coef_beta[coefficient_base + BETA_COEF0] * d_rmemory_strain[mem_off] +
            d_pml_coef_beta[coefficient_base + BETA_COEF1] * new_g +
            d_pml_coef_beta[coefficient_base + BETA_COEF2] * old_g;
    }

    // --- 3b. Update LX/LY/LZ memory with alpha convolution ---
    constexpr int ALPHA_PER_DIR = 3;
    size_t base_node = elem_off + n;
    const sem::Real* alpha_base = &d_pml_coef_alpha[base_node * 9];

    // LX: alpha_x (CONV_X)
    sem::Real ax0 = alpha_base[CONV_X * ALPHA_PER_DIR + 0];
    sem::Real ax1 = alpha_base[CONV_X * ALPHA_PER_DIR + 1];
    sem::Real ax2 = alpha_base[CONV_X * ALPHA_PER_DIR + 2];
    int lx_grads[] = {DUY_DY, DUY_DZ, DUZ_DY, DUZ_DZ};
    for (int gi = 0; gi < 4; ++gi) {
        int grad = lx_grads[gi];
        int slot = lx_slot_for_grad(grad);
        size_t mem_off = lx_memory_offset(base_node, slot);
        d_rmemory_strain[mem_off] = ax0 * d_rmemory_strain[mem_off] + ax1 * new_phys_grad[grad] +
                                    ax2 * old_phys_grad[grad];
    }

    // LY: alpha_y (CONV_Y)
    sem::Real ay0 = alpha_base[CONV_Y * ALPHA_PER_DIR + 0];
    sem::Real ay1 = alpha_base[CONV_Y * ALPHA_PER_DIR + 1];
    sem::Real ay2 = alpha_base[CONV_Y * ALPHA_PER_DIR + 2];
    int ly_grads[] = {DUX_DX, DUX_DZ, DUZ_DX, DUZ_DZ};
    for (int gi = 0; gi < 4; ++gi) {
        int grad = ly_grads[gi];
        int slot = ly_slot_for_grad(grad);
        size_t mem_off = ly_memory_offset(base_node, slot);
        d_rmemory_strain[mem_off] = ay0 * d_rmemory_strain[mem_off] + ay1 * new_phys_grad[grad] +
                                    ay2 * old_phys_grad[grad];
    }

    // LZ: alpha_z (CONV_Z)
    sem::Real az0 = alpha_base[CONV_Z * ALPHA_PER_DIR + 0];
    sem::Real az1 = alpha_base[CONV_Z * ALPHA_PER_DIR + 1];
    sem::Real az2 = alpha_base[CONV_Z * ALPHA_PER_DIR + 2];
    int lz_grads[] = {DUX_DX, DUX_DY, DUY_DX, DUY_DY};
    for (int gi = 0; gi < 4; ++gi) {
        int grad = lz_grads[gi];
        int slot = lz_slot_for_grad(grad);
        size_t mem_off = lz_memory_offset(base_node, slot);
        d_rmemory_strain[mem_off] = az0 * d_rmemory_strain[mem_off] + az1 * new_phys_grad[grad] +
                                    az2 * old_phys_grad[grad];
    }
}

// Per-node acceleration correction (Ā₁…Ā₅).
// Adds PML contribution to element-local residual.
__global__ void cpml_accel_kernel(sem::Real* d_residual, const sem::Real* d_rank_node_displacement,
                                  const sem::Real* d_rank_node_velocity,
                                  const sem::Real* d_rank_node_acceleration,
                                  const int* d_local_cell2rank_node, const int32_t* d_pml_region,
                                  const sem::Real* d_pml_coef_abar,
                                  const sem::Real* d_rmemory_displ, const sem::Real* d_density,
                                  const sem::Real* d_jacobian, const sem::Real* d_weights,
                                  int ngll, int n_local_cell, int n_node, sem::Real half_dt) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_local_cell * n_node)
        return;

    int e = idx / n_node;
    if (d_pml_region[e] == 0)
        return;

    int n = idx % n_node;
    int elem_off = e * n_node;
    int rank_node = d_local_cell2rank_node[idx];
    int rank_dof = rank_node * 3;

    // GLL weight product
    int nk = n % ngll;
    int nj = (n / ngll) % ngll;
    int ni = n / (ngll * ngll);
    sem::Real wgll = d_weights[ni] * d_weights[nj] * d_weights[nk];

    // Coefficients Ā₁…Ā₅
    int node_coef_off = (elem_off + n) * 5;
    sem::Real A1 = d_pml_coef_abar[node_coef_off + 0];
    sem::Real A2 = d_pml_coef_abar[node_coef_off + 1];
    sem::Real A3 = d_pml_coef_abar[node_coef_off + 2];
    sem::Real A4 = d_pml_coef_abar[node_coef_off + 3];
    sem::Real A5 = d_pml_coef_abar[node_coef_off + 4];

    // Scale factor: w * ρ * J (matches SPECFEM3D pml_compute_accel_contribution)
    sem::Real rho = d_density[elem_off + n];
    sem::Real jac = d_jacobian[elem_off + n];
    sem::Real rho_val = (rho > 0.0f) ? rho : 0.0f;
    sem::Real scale = wgll * rho_val * jac;

    int node_mem_off = (elem_off + n) * 9;
    int elem_resid_off = idx * 3;

    for (int comp = 0; comp < 3; ++comp) {
        sem::Real u_val = d_rank_node_displacement[rank_dof + comp];
        sem::Real v_val = d_rank_node_velocity[rank_dof + comp] +
                          half_dt * d_rank_node_acceleration[rank_dof + comp];
        sem::Real mem_x = d_rmemory_displ[node_mem_off + comp * 3 + 0];
        sem::Real mem_y = d_rmemory_displ[node_mem_off + comp * 3 + 1];
        sem::Real mem_z = d_rmemory_displ[node_mem_off + comp * 3 + 2];

        sem::Real accel_pml =
            scale * (A1 * v_val + A2 * u_val + A3 * mem_x + A4 * mem_y + A5 * mem_z);
        // SPECFEM3D sign: accel -= PML (our residual has negative sign built in)
        d_residual[elem_resid_off + comp] -= accel_pml;
    }
}

// -----------------------------------------------------------------------
// Host wrappers
// -----------------------------------------------------------------------

void cuda_cpml_update_displ_fields(CudaDeviceState& state, sem::Real solver_dt, int n_node) {
    if (!state.has_cpml)
        return;

    constexpr sem::Real THETA_CPML = 1.0f / 8.0f;
    sem::Real c1 = (1.0f - 2.0f * THETA_CPML) * 0.5f * solver_dt;
    sem::Real c2 = (1.0f - THETA_CPML) * 0.5f * solver_dt * solver_dt;
    sem::Real half_dt = 0.5f * solver_dt;

    int n_total = state.n_local_cell * n_node;
    cpml_displ_fields_kernel<<<grid_blocks(n_total), 256>>>(
        state.d_pml_displ_new, state.d_pml_displ_old, state.d_rank_node_displacement,
        state.d_rank_node_displacement_tilde, state.d_rank_node_velocity,
        state.d_rank_node_acceleration, state.d_local_cell2rank_node, state.d_pml_region,
        state.n_local_cell, n_node, c1, c2, half_dt);
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native: update C-PML displacement memory variables (A₁–A₅).
void cuda_cpml_update_displ_memory(CudaDeviceState& state, int n_node) {
    if (!state.has_cpml)
        return;

    int n_total = state.n_local_cell * n_node;
    cpml_displ_memory_kernel<<<grid_blocks(n_total), 256>>>(
        state.d_rmemory_displ, state.d_pml_displ_new, state.d_pml_displ_old,
        state.d_pml_coef_alpha, state.d_pml_region, state.n_local_cell, n_node);
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native: update C-PML strain memory variables (A₆–A₂₃).
void cuda_cpml_update_strain_memory(CudaDeviceState& state, int ngll, int n_node) {
    if (!state.has_cpml)
        return;

    int n_total = state.n_local_cell * n_node;
    cpml_strain_memory_kernel<<<grid_blocks(n_total), 256>>>(
        state.d_rmemory_strain, state.d_pml_displ_new, state.d_pml_displ_old,
        state.d_pml_coef_beta, state.d_pml_coef_alpha, state.d_pml_region,
        state.d_derivative_matrix, state.d_dxi_dx, ngll, state.n_local_cell, n_node);
    SEM_CUDA_CHECK(cudaGetLastError());
}

/// GPU-native: add C-PML acceleration correction to element residual.
void cuda_cpml_accel_contribution(CudaDeviceState& state, sem::Real solver_dt, int ngll,
                                  int n_node) {
    if (!state.has_cpml)
        return;

    int n_total = state.n_local_cell * n_node;
    cpml_accel_kernel<<<grid_blocks(n_total), 256>>>(
        state.d_local_cell_residual, state.d_rank_node_displacement_tilde,
        state.d_rank_node_velocity, state.d_rank_node_acceleration, state.d_local_cell2rank_node,
        state.d_pml_region, state.d_pml_coef_abar, state.d_rmemory_displ, state.d_density,
        state.d_jacobian, state.d_weights, ngll, state.n_local_cell, n_node, 0.5f * solver_dt);
    SEM_CUDA_CHECK(cudaGetLastError());
}
// =======================================================================
// Allocation / free
// =======================================================================

CudaDeviceState cuda_allocate_state(
    int n_local_cell, int ngll, const std::vector<sem::Real>& mass,
    const std::vector<sem::Real>& pml_damping, const std::vector<sem::Real>& dxi_dx,
    const std::vector<sem::Real>& jacobian, const std::vector<sem::Real>& lambda_,
    const std::vector<sem::Real>& mu_, const sem::Real* host_derivative_matrix,
    const sem::Real* h_weights, const ConfigData& cfg, int n_local_cell_dof,
    const std::vector<int32_t>& local_cell2rank_node, int n_rank_node,
    const std::vector<sem::Real>& rank_node_mass,
    const std::vector<sem::Real>& rank_node_damping) {
    CudaDeviceState state;
    state.n_dof = n_local_cell_dof;
    state.n_local_cell_dof = n_local_cell_dof;
    state.n_total_nodes = n_local_cell * ngll * ngll * ngll;
    state.n_node = ngll * ngll * ngll;
    state.n_src_cell = cfg.n_src_cell;
    state.n_local_cell = n_local_cell;

    // Detect global DOF mode
    state.use_global_dof = (n_rank_node > 0 && !local_cell2rank_node.empty());
    state.n_rank_node = n_rank_node;

    // Allocate read-only data
    auto alloc_d = [](auto*& ptr, size_t bytes) { SEM_CUDA_CHECK(cudaMalloc(&ptr, bytes)); };
    auto upload = [](auto* d_ptr, const auto* h_ptr, size_t bytes) {
        SEM_CUDA_CHECK(cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice));
    };

    alloc_d(state.d_mass, state.n_total_nodes * sizeof(sem::Real));
    alloc_d(state.d_pml, state.n_total_nodes * sizeof(sem::Real));
    alloc_d(state.d_dxi_dx, state.n_total_nodes * 9 * sizeof(sem::Real));
    alloc_d(state.d_jacobian, state.n_total_nodes * sizeof(sem::Real));
    alloc_d(state.d_lambda_, state.n_total_nodes * sizeof(sem::Real));
    alloc_d(state.d_mu_, state.n_total_nodes * sizeof(sem::Real));
    int derivative_matrix_bytes = ngll * ngll * sizeof(sem::Real);
    alloc_d(state.d_derivative_matrix, derivative_matrix_bytes);
    alloc_d(state.d_weights, ngll * sizeof(sem::Real));
    if (state.n_src_cell > 0) {
        alloc_d(state.d_src_elem_offsets, static_cast<size_t>(state.n_src_cell) * sizeof(int));
        SEM_CUDA_CHECK(cudaMemset(state.d_src_elem_offsets, 0,
                                  static_cast<size_t>(state.n_src_cell) * sizeof(int)));
        if (!cfg.src_weights.empty()) {
            const size_t weights_bytes = cfg.src_weights.size() * sizeof(sem::Real);
            alloc_d(state.d_src_weights, weights_bytes);
            upload(state.d_src_weights, cfg.src_weights.data(), weights_bytes);
        }
    }

    upload(state.d_mass, mass.data(),
           static_cast<size_t>(state.n_total_nodes) * sizeof(sem::Real));
    upload(state.d_pml, pml_damping.data(),
           static_cast<size_t>(state.n_total_nodes) * sizeof(sem::Real));
    upload(state.d_dxi_dx, dxi_dx.data(),
           static_cast<size_t>(state.n_total_nodes) * 9 * sizeof(sem::Real));
    upload(state.d_jacobian, jacobian.data(),
           static_cast<size_t>(state.n_total_nodes) * sizeof(sem::Real));
    upload(state.d_lambda_, lambda_.data(),
           static_cast<size_t>(state.n_total_nodes) * sizeof(sem::Real));
    upload(state.d_mu_, mu_.data(), static_cast<size_t>(state.n_total_nodes) * sizeof(sem::Real));
    upload(state.d_derivative_matrix, host_derivative_matrix, derivative_matrix_bytes);
    upload(state.d_weights, h_weights, static_cast<size_t>(ngll) * sizeof(sem::Real));

    if (state.use_global_dof) {
        // --- Global DOF arrays ---
        alloc_d(state.d_local_cell2rank_node, state.n_total_nodes * sizeof(int));
        upload(state.d_local_cell2rank_node, local_cell2rank_node.data(),
               state.n_total_nodes * sizeof(int32_t));

        alloc_d(state.d_rank_node_mass, n_rank_node * sizeof(sem::Real));
        upload(state.d_rank_node_mass, rank_node_mass.data(), n_rank_node * sizeof(sem::Real));

        alloc_d(state.d_rank_node_damping, n_rank_node * sizeof(sem::Real));
        upload(state.d_rank_node_damping, rank_node_damping.data(),
               n_rank_node * sizeof(sem::Real));

        // Global state vectors
        int n_glob_dof = n_rank_node * 3;
        alloc_d(state.d_rank_node_displacement, n_glob_dof * sizeof(sem::Real));
        alloc_d(state.d_rank_node_velocity, n_glob_dof * sizeof(sem::Real));
        alloc_d(state.d_rank_node_acceleration, n_glob_dof * sizeof(sem::Real));
        alloc_d(state.d_rank_node_residual, n_glob_dof * sizeof(sem::Real));
        alloc_d(state.d_rank_node_displacement_tilde, n_glob_dof * sizeof(sem::Real));

        SEM_CUDA_CHECK(
            cudaMemset(state.d_rank_node_displacement, 0, n_glob_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(cudaMemset(state.d_rank_node_velocity, 0, n_glob_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(
            cudaMemset(state.d_rank_node_acceleration, 0, n_glob_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(cudaMemset(state.d_rank_node_residual, 0, n_glob_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(
            cudaMemset(state.d_rank_node_displacement_tilde, 0, n_glob_dof * sizeof(sem::Real)));

        // Element-local temp arrays for kernel
        alloc_d(state.d_local_cell_displacement, n_local_cell_dof * sizeof(sem::Real));
        alloc_d(state.d_local_cell_residual, n_local_cell_dof * sizeof(sem::Real));
        SEM_CUDA_CHECK(
            cudaMemset(state.d_local_cell_displacement, 0, n_local_cell_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(
            cudaMemset(state.d_local_cell_residual, 0, n_local_cell_dof * sizeof(sem::Real)));
    } else {
        // --- Legacy element-local state ---
        alloc_d(state.d_displacement, n_local_cell_dof * sizeof(sem::Real));
        alloc_d(state.d_velocity, n_local_cell_dof * sizeof(sem::Real));
        alloc_d(state.d_acceleration, n_local_cell_dof * sizeof(sem::Real));
        alloc_d(state.d_residual, n_local_cell_dof * sizeof(sem::Real));
        alloc_d(state.d_displacement_tilde, n_local_cell_dof * sizeof(sem::Real));

        SEM_CUDA_CHECK(cudaMemset(state.d_displacement, 0, n_local_cell_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(cudaMemset(state.d_velocity, 0, n_local_cell_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(cudaMemset(state.d_acceleration, 0, n_local_cell_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(cudaMemset(state.d_residual, 0, n_local_cell_dof * sizeof(sem::Real)));
        SEM_CUDA_CHECK(
            cudaMemset(state.d_displacement_tilde, 0, n_local_cell_dof * sizeof(sem::Real)));
    }

    state.allocated = true;
    return state;
}

/// Upload C-PML coefficient arrays from RankData to device buffers.
void cuda_upload_cpml_data(CudaDeviceState& state, const RankData& part, int n_node) {
    if (!part.has_cpml || !state.allocated)
        return;

    auto upload = [](auto*& d_ptr, const auto& host_vec, size_t elem_size) {
        if (!host_vec.empty()) {
            size_t bytes = host_vec.size() * elem_size;
            SEM_CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
            SEM_CUDA_CHECK(cudaMemcpy(d_ptr, host_vec.data(), bytes, cudaMemcpyHostToDevice));
        }
    };

    int n_pml_nodes = part.n_local_cell * n_node;

    state.wall_count = part.cpml_wall_nodes.size();
    upload(state.d_wall_nodes, part.cpml_wall_nodes, sizeof(int32_t));
    upload(state.d_pml_region, part.pml_region, sizeof(int32_t));
    upload(state.d_pml_coef_alpha, part.pml_coef_alpha, sizeof(sem::Real));
    upload(state.d_pml_coef_beta, part.pml_coef_beta, sizeof(sem::Real));
    upload(state.d_pml_coef_abar, part.pml_coef_abar, sizeof(sem::Real));
    upload(state.d_pml_coef_strain, part.pml_coef_strain, sizeof(sem::Real));
    upload(state.d_pml_displ_old, part.pml_displ_old, sizeof(sem::Real));
    upload(state.d_pml_displ_new, part.pml_displ_new, sizeof(sem::Real));
    upload(state.d_rmemory_displ, part.rmemory_displ, sizeof(sem::Real));
    upload(state.d_rmemory_strain, part.rmemory_strain, sizeof(sem::Real));
    upload(state.d_density, part.density, sizeof(sem::Real));

    state.n_pml_nodes_used = n_pml_nodes;
    state.has_cpml = true;
}

void cuda_copy_cpml_to_host(const CudaDeviceState& state, RankData& part) {
    if (!state.has_cpml || !part.has_cpml)
        return;

    SEM_CUDA_CHECK(cudaMemcpy(part.pml_displ_old.data(), state.d_pml_displ_old,
                              part.pml_displ_old.size() * sizeof(sem::Real),
                              cudaMemcpyDeviceToHost));
    SEM_CUDA_CHECK(cudaMemcpy(part.pml_displ_new.data(), state.d_pml_displ_new,
                              part.pml_displ_new.size() * sizeof(sem::Real),
                              cudaMemcpyDeviceToHost));
    SEM_CUDA_CHECK(cudaMemcpy(part.rmemory_displ.data(), state.d_rmemory_displ,
                              part.rmemory_displ.size() * sizeof(sem::Real),
                              cudaMemcpyDeviceToHost));
    SEM_CUDA_CHECK(cudaMemcpy(part.rmemory_strain.data(), state.d_rmemory_strain,
                              part.rmemory_strain.size() * sizeof(sem::Real),
                              cudaMemcpyDeviceToHost));
}

/// Free C-PML device buffers allocated by cuda_allocate_state.
void cuda_free_cpml_data(CudaDeviceState& state) {
    if (!state.has_cpml)
        return;
    auto f = [](auto*& ptr) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };
    f(state.d_wall_nodes);
    state.wall_count = 0;
    f(state.d_pml_region);
    f(state.d_pml_coef_alpha);
    f(state.d_pml_coef_beta);
    f(state.d_pml_coef_abar);
    f(state.d_pml_coef_strain);
    f(state.d_pml_displ_old);
    f(state.d_pml_displ_new);
    f(state.d_rmemory_displ);
    f(state.d_rmemory_strain);
    f(state.d_density);
    state.has_cpml = false;
    state.n_pml_nodes_used = 0;
}

// ---------------------------------------------------------------------------
// SLS attenuation — device upload / free
// ---------------------------------------------------------------------------

void cuda_upload_sls_data(CudaDeviceState& state, const RankData& part, int n_node) {
    if (!part.has_attenuation || !state.allocated)
        return;

    auto upload = [](auto*& d_ptr, const auto& host_vec, size_t elem_size) {
        if (!host_vec.empty()) {
            size_t bytes = host_vec.size() * elem_size;
            SEM_CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
            SEM_CUDA_CHECK(cudaMemcpy(d_ptr, host_vec.data(), bytes, cudaMemcpyHostToDevice));
        }
    };

    upload(state.d_rmemory_sls, part.rmemory_sls, sizeof(sem::Real));
    upload(state.d_strain_old, part.strain_old, sizeof(sem::Real));
    upload(state.d_sls_decay, part.sls_decay, sizeof(sem::Real));
    upload(state.d_sls_forcing_mu, part.sls_forcing_mu, sizeof(sem::Real));
    upload(state.d_sls_forcing_kappa, part.sls_forcing_kappa, sizeof(sem::Real));

    state.has_attenuation = true;
}

void cuda_copy_sls_to_host(const CudaDeviceState& state, RankData& part) {
    if (!state.has_attenuation)
        return;
    SEM_CUDA_CHECK(cudaMemcpy(part.rmemory_sls.data(), state.d_rmemory_sls,
                              part.rmemory_sls.size() * sizeof(sem::Real),
                              cudaMemcpyDeviceToHost));
    SEM_CUDA_CHECK(cudaMemcpy(part.strain_old.data(), state.d_strain_old,
                              part.strain_old.size() * sizeof(sem::Real), cudaMemcpyDeviceToHost));
}

void cuda_copy_sls_memory_to_host(const CudaDeviceState& state, RankData& part) {
    if (!state.has_attenuation || !part.has_attenuation)
        return;
    SEM_CUDA_CHECK(cudaMemcpy(part.rmemory_sls.data(), state.d_rmemory_sls,
                              part.rmemory_sls.size() * sizeof(sem::Real),
                              cudaMemcpyDeviceToHost));
}

/// Free SLS attenuation device buffers.
void cuda_free_sls_data(CudaDeviceState& state) {
    if (!state.has_attenuation)
        return;
    auto f = [](auto*& ptr) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };
    f(state.d_rmemory_sls);
    f(state.d_strain_old);
    f(state.d_sls_decay);
    f(state.d_sls_forcing_mu);
    f(state.d_sls_forcing_kappa);
    state.has_attenuation = false;
}

/// Free all GPU buffers and reset CudaDeviceState.
void cuda_free_state(CudaDeviceState& state) {
    if (!state.allocated)
        return;
    cuda_free_cpml_data(state);
    cuda_free_sls_data(state);
    auto f = [](auto*& ptr) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };
    f(state.d_mass);
    f(state.d_pml);
    f(state.d_dxi_dx);
    f(state.d_jacobian);
    f(state.d_lambda_);
    f(state.d_mu_);
    f(state.d_derivative_matrix);
    f(state.d_weights);
    f(state.d_src_elem_offsets);
    f(state.d_src_weights);
    // Element-local state
    f(state.d_displacement);
    f(state.d_velocity);
    f(state.d_acceleration);
    f(state.d_residual);
    f(state.d_displacement_tilde);
    // Global state
    f(state.d_rank_node_displacement);
    f(state.d_rank_node_displacement_tilde);
    f(state.d_rank_node_velocity);
    f(state.d_rank_node_acceleration);
    f(state.d_rank_node_residual);
    f(state.d_rank_node_mass);
    f(state.d_rank_node_damping);
    f(state.d_local_cell2rank_node);
    f(state.d_local_cell_displacement);
    f(state.d_local_cell_residual);
    // Station sampling buffers
    f(state.d_station_cont_cells);
    f(state.d_station_cont_weights);
    f(state.d_station_strain_cells);
    f(state.d_station_strain_weights);
    f(state.d_station_strain_grad_weights);
    f(state.d_station_disp_out);
    f(state.d_station_vel_out);
    f(state.d_station_acc_out);
    f(state.d_station_strain_out);
    f(state.d_station_stress_out);
    f(state.d_station_rotation_out);
    f(state.d_station_divergence_out);
    f(state.d_station_pressure_out);
    state.n_station_cont = 0;
    state.n_station_strain = 0;
    state.allocated = false;
}

}  // namespace sem
