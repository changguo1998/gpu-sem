#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sem/precision.hpp"

namespace sem {

struct OutputFieldMask {
    bool displacement = false;
    bool velocity = false;
    bool acceleration = false;
    bool strain = false;
    bool stress = false;
    bool rotation = false;
    bool divergence = false;
    bool pressure = false;

    bool any_nodal() const noexcept { return displacement || velocity || acceleration; }
    bool any_element_local() const noexcept {
        return strain || stress || rotation || divergence || pressure;
    }
    bool needs_constitutive() const noexcept { return stress || pressure; }
    bool any() const noexcept { return any_nodal() || any_element_local(); }
};

struct WavefieldOutputSettings {
    bool enabled = false;
    OutputFieldMask fields;
    double dt_s = 0.0;
    int stride = 0;
    std::string precision = "float32";
    bool include_pml = false;
};

struct StationOutputSettings {
    bool enabled = false;
    OutputFieldMask fields;
    double dt_s = 0.0;
    int stride = 0;
    std::string precision = "float32";
    int n_stations = 0;
    int n_strain_entries = 0;
    std::vector<std::string> names;
    std::vector<double> coords;                  // [n_stations * 3]
    std::vector<int64_t> canonical_cell_ids;     // [n_stations]
    std::vector<sem::Real> canonical_weights;    // [n_stations * n_node]
    std::vector<int32_t> strain_station_index;   // [n_strain_entries]
    std::vector<int64_t> strain_cell_ids;        // [n_strain_entries]
    std::vector<sem::Real> strain_weights;       // [n_strain_entries * n_node]
    std::vector<sem::Real> strain_grad_weights;  // [n_strain_entries * n_node * 3]
    std::vector<double> strain_cell_centroids;   // [n_strain_entries * 3]
    std::vector<double> strain_vp_m_s;           // [n_strain_entries]
    std::vector<double> strain_vs_m_s;           // [n_strain_entries]
    std::vector<double> strain_density_kg_m3;    // [n_strain_entries]
};

// --- Quadrature ---
struct GLLQuad {
    int N;
    std::vector<sem::Real> points;       // N+1 GLL nodes in [-1,1]
    std::vector<sem::Real> weights;      // N+1 quadrature weights
    std::vector<sem::Real> derivatives;  // (N+1)x(N+1) flattened derivative matrix
};

// --- Per-rank data (subset of partition_{r}.h5) ---
// Material, geometric quantities are stored as flat arrays indexed
// by local element + GLL node. No separate MaterialProperties/PMProfile structs --
// everything is precomputed at GLL nodes in partition_{r}.h5.
struct RankData {
    int n_local_cell = 0, n_ghost_cell = 0, n_total_cell = 0;
    int ngll = 0;  // N+1, extracted from partition array shapes
    int source_partition_start = 0;
    int source_partition_count = 1;

    std::vector<int64_t> local_cell_ids;  // 1-based global element IDs
    std::vector<int64_t> ghost_cell_ids;
    std::vector<int32_t> ghost_owners;  // which rank owns each ghost

    // Precomputed fields at GLL nodes (element-first, flattened: [n_elem * NGLL^3, ...])
    std::vector<sem::Real> coords;           // (x,y,z) per GLL node
    std::vector<sem::Real> jacobian;         // det(J) per GLL node
    std::vector<sem::Real> dxi_dx;           // d(xi_i)/dx_j per GLL node, 9 values
    std::vector<sem::Real> mass;             // lumped mass diagonal per GLL node
    std::vector<sem::Real> vp, vs, density;  // material at GLL nodes
    std::vector<sem::Real> lambda_, mu_;     // precomputed elastic coefficients at GLL nodes
    std::vector<sem::Real> pml_damping;      // PML damping, 0=interior (legacy linear-ramp)
    std::vector<int8_t> is_pml;              // [n_local_cell] 1=PML, 0=interior

    std::vector<int32_t> cpml_wall_nodes;  // Unique constrained rank nodes

    // C-PML data (recursive convolution PML, Wang et al. 2006)
    // Per-element region code: 0=interior, 1-7=PML region (see cpml.md §2.2)
    std::vector<int32_t> pml_region;  // [n_local_cell]
    // Precomputed convolution coefficients (flattened: [n_local_cell * n_node * N])
    std::vector<sem::Real> pml_coef_alpha;   // [n_local_cell * n_node * 9]  α conv coefs
    std::vector<sem::Real> pml_coef_beta;    // [n_local_cell * n_node * 9]  β conv coefs
    std::vector<sem::Real> pml_coef_abar;    // [n_local_cell * n_node * 5]  Ā₁…Ā₅
    std::vector<sem::Real> pml_coef_strain;  // [n_local_cell * n_node * 18] A₆…A₂₃
    // Runtime memory state (allocated at startup, saved/restored in restart)
    std::vector<sem::Real> pml_displ_old;   // [n_local_cell * n_node * 3]  prev step
    std::vector<sem::Real> pml_displ_new;   // [n_local_cell * n_node * 3]  curr step
    std::vector<sem::Real> rmemory_displ;   // [n_local_cell * n_node * 9]  3comp×3dir
    std::vector<sem::Real> rmemory_strain;  // [n_local_cell * n_node * 39] 27 lijk + 12 lx/ly/lz
    bool has_cpml = false;                  // true if C-PML data loaded

    // --- SLS viscoelastic attenuation ---
    bool has_attenuation = false;  // true if SLS data loaded

    // Per-node relaxation times (read from model.h5, shape [n_rank_node × N_SLS])
    std::vector<sem::Real> tau_sigma;          // τ_σ — stress relaxation times
    std::vector<sem::Real> tau_epsilon_mu;     // τ_ε — shear relaxation times
    std::vector<sem::Real> tau_epsilon_kappa;  // τ_ε — bulk relaxation times

    // Per-node precomputed coefficients
    std::vector<sem::Real> sls_decay;          // [node, mechanism]
    std::vector<sem::Real> sls_forcing_mu;     // [node, mechanism, previous/current]
    std::vector<sem::Real> sls_forcing_kappa;  // [node, mechanism, previous/current]

    // Per-node SLS memory stress tensors [n_rank_node × MEMORY_PER_NODE]
    // Layout: for each node, for each SLS mechanism (0..N_SLS-1):
    //   R_dev_xx, R_dev_yy, R_bulk_trace, R_xy, R_xz, R_yz
    std::vector<sem::Real> rmemory_sls;

    // Previous-step strain [node, dev_xx, dev_yy, trace, xy, xz, yz]
    std::vector<sem::Real> strain_old;

    // Rank-level node numbering (CG-SEM assembly)
    std::vector<int32_t> local_cell2rank_node;    // [n_local_cell * n_node] — compact rank-level
                                                  // ibool (0..n_rank_node-1) for solver CG-SEM
    std::vector<int32_t> local_cell2global_node;  // [n_local_cell * n_node] — global ibool
                                                  // (0..n_global_node-1) for partition merge
    int n_rank_node = 0;                          // unique rank-level nodes on this rank

    // Exchange patterns for MPI halo: per-neighbor send/recv DOF index lists.
    // send_dof_indices[i]: local DOF index to send to neighbor i
    // recv_dof_indices[i]: local DOF index to receive from neighbor i
    struct ExchangePattern {
        int neighbor_rank;
        std::vector<int> send_dof_indices;  // local DOF indices to send
        std::vector<int> recv_dof_indices;  // local DOF indices to receive into (ghost DOFs)
    };
    std::vector<ExchangePattern> exchange_patterns;
};

// --- Simulation configuration (from config.h5) ---
struct ConfigData {
    int periodic_mode = 0;
    double periodic_length_m = 0.0;
    double periodic_amplitude_m = 0.0;
    int periodic_component = 0;
    int periodic_ranks = 1;
    std::string title;
    int polynomial_order = 0;
    double solver_dt = 0.0;    // Solver timestep for Newmark loop
    double output_dt_s = 0.0;  // User-specified snapshot interval
    int snapshot_stride = 1;   // Solver steps per snapshot
    int nsteps = 0;            // Total solver steps
    double cfl_safety = 1.0;
    std::string snapshot_precision = "float32";  // "float32" or "float64"

    // Domain bounds
    double xmin = 0.0, xmax = 0.0;
    double ymin = 0.0, ymax = 0.0;
    double zmin = 0.0, zmax = 0.0;

    // Mesh / PML / restart
    int nx_elements = 0, ny_elements = 0, nz_elements = 0;
    int pml_xmin = 0, pml_xmax = 0, pml_ymin = 0, pml_ymax = 0, pml_zmin = 0, pml_zmax = 0;
    int log_stride = 1;         // Progress-report interval (steps)
    double restart_dt_s = 0.0;  // 0 = no restart
    int restart_stride = 0;     // 0 = no restart

    // Source
    std::vector<sem::Real> stf_t;
    std::vector<sem::Real> stf_values;
    double source_x = 0.0, source_y = 0.0, source_z = 0.0;
    std::array<sem::Real, 3> source_force_vector = {0.0, 0.0, 1.0};

    // Configurable outputs
    WavefieldOutputSettings wavefield_output;
    StationOutputSettings station_output;

    // Source elements (precomputed by preprocess/source_locator.py)
    std::vector<int64_t> src_cell_ids;   // global 1-based element IDs containing source
    std::vector<sem::Real> src_weights;  // flat [n_src_cell, NGLL, NGLL, NGLL] Lagrange weights
    int n_src_cell = 0;                  // convenience count
};

}  // namespace sem
