#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "sem/cuda_check.hpp"
#include "sem/station.hpp"
#include "sem/types.hpp"

namespace sem {

// -----------------------------------------------------------------------
// CudaDeviceState — persistent GPU-side state for single-GPU mode
// -----------------------------------------------------------------------
/// Manages all device buffers needed for the GPU-native time loop.
/// Allocates once, holds state across timesteps, frees at end.
/// Recording extraction (strain + displacement per GLL node) is done
/// on the host side in solver.cpp; GPU only handles element residual +
/// Newmark time stepping.
struct CudaDeviceState {
    // --- Geometry buffers (uploaded once, persistent) ---
    sem::Real* d_mass = nullptr;      // [n_total_nodes] lumped mass (element-local)
    sem::Real* d_pml = nullptr;       // [n_total_nodes] PML damping profile (element-local)
    sem::Real* d_dxi_dx = nullptr;    // [n_total_nodes * 9]
    sem::Real* d_jacobian = nullptr;  // [n_total_nodes]
    sem::Real* d_lambda_ = nullptr;   // [n_total_nodes] λ at GLL nodes
    sem::Real* d_mu_ = nullptr;       // [n_total_nodes] μ at GLL nodes
    sem::Real* d_density = nullptr;   // [n_total_nodes] density at GLL nodes
    sem::Real* d_derivative_matrix = nullptr;  // [ngll * ngll] derivative matrix
    sem::Real* d_weights = nullptr;            // [ngll] quadrature weights
    int* d_src_elem_offsets = nullptr;         // [n_src_cell] local element index for source elems
    sem::Real* d_src_weights = nullptr;  // [n_src_cell * n_node] Lagrange weights (uploaded once)

    // --- C-PML device buffers (persistent, allocated when has_cpml) ---
    int32_t* d_wall_nodes = nullptr;
    int wall_count = 0;
    int32_t* d_pml_region = nullptr;         // [n_local_cell]
    sem::Real* d_pml_coef_alpha = nullptr;   // [n_total_nodes * 9]
    sem::Real* d_pml_coef_beta = nullptr;    // [n_total_nodes * 9]
    sem::Real* d_pml_coef_abar = nullptr;    // [n_total_nodes * 5]
    sem::Real* d_pml_coef_strain = nullptr;  // [n_total_nodes * 18]
    sem::Real* d_pml_displ_old = nullptr;    // [n_total_nodes * 3]
    sem::Real* d_pml_displ_new = nullptr;    // [n_total_nodes * 3]
    sem::Real* d_rmemory_displ = nullptr;    // [n_total_nodes * 9]
    sem::Real* d_rmemory_strain = nullptr;   // [n_total_nodes * 27]
    int n_pml_nodes_used = 0;                // number of actual C-PML GLL nodes
    bool has_cpml = false;

    // --- SLS attenuation device buffers (persistent, allocated when has_attenuation) ---
    sem::Real* d_rmemory_sls = nullptr;        // [n_total_nodes * MEMORY_PER_NODE]
    sem::Real* d_strain_old = nullptr;         // [n_total_nodes * VOIGT_COMPONENTS]
    sem::Real* d_sls_decay = nullptr;          // [n_total_nodes * N_SLS]
    sem::Real* d_sls_forcing_mu = nullptr;     // [n_total_nodes * N_SLS * 2]
    sem::Real* d_sls_forcing_kappa = nullptr;  // [n_total_nodes * N_SLS * 2]
    bool has_attenuation = false;

    // --- Global DOF arrays (CG-SEM assembly) ---
    sem::Real* d_rank_node_mass = nullptr;     // [n_rank_node] — per-node mass
    sem::Real* d_rank_node_damping = nullptr;  // [n_rank_node] — per-node damping
    int* d_local_cell2rank_node = nullptr;  // [n_local_cell * n_node] — flat element→node id map

    // --- Per-node state vectors (CG-SEM, allocated when use_global_dof) ---
    sem::Real* d_rank_node_displacement = nullptr;        // [n_rank_node * 3]
    sem::Real* d_rank_node_displacement_tilde = nullptr;  // [n_rank_node * 3] — predictor output
    sem::Real* d_rank_node_velocity = nullptr;            // [n_rank_node * 3]
    sem::Real* d_rank_node_acceleration = nullptr;        // [n_rank_node * 3]
    sem::Real* d_rank_node_residual = nullptr;            // [n_rank_node * 3] — global residual

    // --- Element-local temp arrays for kernel (always element-local) ---
    sem::Real* d_local_cell_displacement = nullptr;  // [n_local_cell * n_node * 3]
    sem::Real* d_local_cell_residual = nullptr;      // [n_local_cell * n_node * 3]

    // --- Per-timestep state (persistent on device) ---
    sem::Real* d_displacement = nullptr;        // [n_dof]
    sem::Real* d_velocity = nullptr;            // [n_dof]
    sem::Real* d_acceleration = nullptr;        // [n_dof]
    sem::Real* d_residual = nullptr;            // [n_dof]
    sem::Real* d_displacement_tilde = nullptr;  // [n_dof]

    // --- Sizes ---
    int n_dof = 0;
    int n_local_cell_dof = 0;  // n_local_cell * n_node * 3 (element-local DOF)
    int n_total_nodes = 0;
    int n_src_cell = 0;
    int n_node = 0;        // NGLL^3
    int n_rank_node = 0;   // unique rank-level nodes (0 = not using global DOF)
    int n_local_cell = 0;  // number of local elements
    bool use_global_dof = false;

    // --- Station sampling device buffers ---
    int n_station_cont = 0;
    int n_station_strain = 0;
    int32_t* d_station_cont_cells = nullptr;
    sem::Real* d_station_cont_weights = nullptr;
    int32_t* d_station_strain_cells = nullptr;
    sem::Real* d_station_strain_weights = nullptr;
    sem::Real* d_station_strain_grad_weights = nullptr;
    sem::Real* d_station_disp_out = nullptr;
    sem::Real* d_station_vel_out = nullptr;
    sem::Real* d_station_acc_out = nullptr;
    sem::Real* d_station_strain_out = nullptr;
    sem::Real* d_station_stress_out = nullptr;
    sem::Real* d_station_rotation_out = nullptr;
    sem::Real* d_station_divergence_out = nullptr;
    sem::Real* d_station_pressure_out = nullptr;

    bool allocated = false;
};

/// Allocate GPU state and upload read-only data (mass, pml, source weights).
/// Recording map is no longer uploaded to GPU — strain extraction happens on host.
CudaDeviceState cuda_allocate_state(
    int n_local_cell, int ngll, const std::vector<sem::Real>& mass,
    const std::vector<sem::Real>& pml_damping, const std::vector<sem::Real>& dxi_dx,
    const std::vector<sem::Real>& jacobian, const std::vector<sem::Real>& lambda_,
    const std::vector<sem::Real>& mu_, const sem::Real* host_derivative_matrix,
    const sem::Real* h_weights, const ConfigData& cfg, int n_local_cell_dof,
    const std::vector<int32_t>& local_cell2rank_node = {}, int n_rank_node = 0,
    const std::vector<sem::Real>& rank_node_mass = {},
    const std::vector<sem::Real>& rank_node_damping = {});

/// Free all device buffers.
void cuda_free_state(CudaDeviceState& state);

// -----------------------------------------------------------------------
// Per-step GPU kernels (host wrappers)
// -----------------------------------------------------------------------

void cuda_zero_wall(const CudaDeviceState& state, Real* field);

/// Newmark predictor.
void cuda_newmark_predict(CudaDeviceState& state, sem::Real solver_dt, sem::Real beta);

/// Zero residual on device (cudaMemset).
void cuda_zero_residual(CudaDeviceState& state);

/// PML damping: d_velocity[i] -= d_pml[node] * d_velocity[i]
void cuda_pml_damping(CudaDeviceState& state);

/// C-PML: update PML displacement fields on device.
void cuda_cpml_update_displ_fields(CudaDeviceState& state, sem::Real solver_dt, int n_node);

/// C-PML: update displacement memory variables on device.
void cuda_cpml_update_displ_memory(CudaDeviceState& state, int n_node);

/// C-PML: update strain memory variables (A₆–A₂₃ convolution) on device.
void cuda_cpml_update_strain_memory(CudaDeviceState& state, int ngll, int n_node);

/// C-PML: add acceleration correction to element-local residual on device.
void cuda_cpml_accel_contribution(CudaDeviceState& state, sem::Real solver_dt, int ngll,
                                  int n_node);

/// Source injection: add (fx, fy, fz) * weights to residual at source element nodes.
void cuda_source_injection(CudaDeviceState& state, sem::Real force_x, sem::Real force_y,
                           sem::Real force_z, int n_src_cell);

/// Newmark corrector.
void cuda_newmark_correct(CudaDeviceState& state, sem::Real solver_dt, sem::Real beta,
                          sem::Real gamma);

/// Copy state vectors to host (for restart / snapshot).
void cuda_copy_state_to_host(const CudaDeviceState& state, std::vector<sem::Real>& h_displacement,
                             std::vector<sem::Real>& h_velocity,
                             std::vector<sem::Real>& h_acceleration);

/// Selective single-field device -> host copies (for configurable wavefield snapshots).
void cuda_copy_displacement_to_host(const CudaDeviceState& state,
                                    std::vector<sem::Real>& h_displacement);
void cuda_copy_velocity_to_host(const CudaDeviceState& state, std::vector<sem::Real>& h_velocity);
void cuda_copy_acceleration_to_host(const CudaDeviceState& state,
                                    std::vector<sem::Real>& h_acceleration);

/// Upload local station bindings and allocate device output buffers.
void cuda_upload_station_data(CudaDeviceState& state, const StationRecorder& recorder);

/// Sample enabled station fields natively on GPU and copy only tiny station arrays D2H.
void cuda_sample_stations(const CudaDeviceState& state, const OutputFieldMask& fields,
                          StationSampleBatch& batch);

/// Upload state vectors from host when resuming a run.
void cuda_copy_state_from_host(CudaDeviceState& state,
                               const std::vector<sem::Real>& h_displacement,
                               const std::vector<sem::Real>& h_velocity,
                               const std::vector<sem::Real>& h_acceleration);

/// Upload legacy PML damping vector from host when resuming a run.
void cuda_copy_damping_from_host(CudaDeviceState& state,
                                 const std::vector<sem::Real>& h_pml_damping);

/// Launch element residual kernel using pre-existing device pointers (GPU-native mode).
void cuda_launch_element_residual(const CudaDeviceState& state, int ngll, int n_elem);

/// Upload C-PML data from RankData to device. Must be called after cuda_allocate_state.
void cuda_upload_cpml_data(CudaDeviceState& state, const struct RankData& part, int n_node);
/// Download C-PML runtime state before writing a restart file.
void cuda_copy_cpml_to_host(const CudaDeviceState& state, struct RankData& part);

/// Free C-PML device buffers.
void cuda_free_cpml_data(CudaDeviceState& state);
/// CG-SEM global scatter: local_cell_residual → rank_node_residual (with atomicAdd).

/// Upload SLS attenuation data from RankData to device.
void cuda_upload_sls_data(CudaDeviceState& state, const struct RankData& part, int n_node);
/// Download SLS runtime state before writing a restart file.
void cuda_copy_sls_to_host(const CudaDeviceState& state, struct RankData& part);
/// Download only SLS memory stresses (e.g. for viscoelastic stress/pressure snapshots).
void cuda_copy_sls_memory_to_host(const CudaDeviceState& state, struct RankData& part);
/// Free SLS device buffers.
void cuda_free_sls_data(CudaDeviceState& state);

/// CG-SEM global scatter: local_cell_residual → rank_node_residual (with atomicAdd).
void cuda_scatter_to_rank(CudaDeviceState& state);

/// CG-SEM global gather: global_displacement → local_cell_displacement.
void cuda_gather_from_rank(CudaDeviceState& state);

/// CG-SEM global gather of predicted displacement for element kernel.
void cuda_gather_predicted(CudaDeviceState& state);

/// Copy predicted displacement (displacement_tilde) device → host for MPI exchange staging.
void cuda_copy_predicted_displacement_to_host(const CudaDeviceState& state, sem::Real* host_buf);

/// Copy predicted displacement host → device after MPI exchange + averaging.
void cuda_copy_predicted_displacement_from_host(CudaDeviceState& state, const sem::Real* host_buf);

/// Copy global residual device → host for MPI halo exchange staging.
void cuda_copy_residual_to_host(const CudaDeviceState& state, sem::Real* host_buf);

/// Copy global residual host → device after MPI halo exchange.
void cuda_copy_residual_from_host(CudaDeviceState& state, const sem::Real* host_buf);

}  // namespace sem
