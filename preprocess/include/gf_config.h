#pragma once
/// gf_config.h — user-defined simulation configuration and material model

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gf {

struct StationSpec {
    std::string name;
    double x_m = 0.0, y_m = 0.0, z_m = 0.0;
    bool allow_pml = false;
};

struct WavefieldOutputConfig {
    bool enabled = true;
    std::vector<std::string> fields = {"strain"};
    double dt_s = 0.0;
    std::string precision = "float32";
    bool include_pml = false;
};

struct StationOutputConfig {
    bool enabled = false;
    std::vector<std::string> fields = {"displacement"};
    double dt_s = 0.0;
    std::string precision = "float32";
    std::vector<StationSpec> stations;
};

struct Config {
    int nx_elements = 0, ny_elements = 0;
    double lx_m = 0.0, ly_m = 0.0, lz_m = 0.0;
    int polynomial_order = 4;
    double output_dt_s = 0.01, total_duration_s = 5.0, cfl_safety = 0.5;
    int log_stride = 100;
    double restart_dt_s = 0.5;
    int snapshot_precision_bytes = 4;
    double storage_limit_gb = 10.0, record_depth_max_m = 0.0;
    std::vector<int> tilex_elements, tiley_elements;
    int n_ranks = 1;
    int pml_xmin = 0, pml_xmax = 0, pml_ymin = 0, pml_ymax = 0;
    int pml_zmin = 0, pml_zmax = 0;
    double source_x_m = 0.0, source_y_m = 0.0, source_z_m = -1.0;
    std::array<double, 3> source_force_vector = {0.0, 0.0, 1.0};
    double source_force_amplitude_n = 1.0e20, f0_for_pml_hz = 2.0;
    WavefieldOutputConfig wavefield_output;
    StationOutputConfig station_output;
    std::string title = "gf_calculation";
};

struct SourceResult {
    std::vector<int> cell_ids;
    std::vector<double> xi, eta, zeta;
    std::vector<std::vector<double>> weights;
    int n_src_cell = 0;
};

struct StationLocationResult {
    std::vector<std::string> names;
    std::vector<double> coords;                 // [n_stations * 3]
    std::vector<int8_t> allow_pml;              // [n_stations]
    std::vector<int64_t> canonical_cell_ids;    // [n_stations]
    std::vector<double> canonical_xi;           // [n_stations * 3]
    std::vector<double> canonical_weights;      // [n_stations * n_node]
    std::vector<int32_t> strain_station_index;  // [n_strain_entries]
    std::vector<int64_t> strain_cell_ids;       // [n_strain_entries]
    std::vector<double> strain_xi;              // [n_strain_entries * 3]
    std::vector<double> strain_grad_weights;    // [n_strain_entries * n_node * 3]
    std::vector<double> strain_cell_centroids;  // [n_strain_entries * 3]
    std::vector<double> strain_vp_m_s;          // [n_strain_entries]
    std::vector<double> strain_vs_m_s;          // [n_strain_entries]
    std::vector<double> strain_density_kg_m3;   // [n_strain_entries]
    int n_stations = 0;
    int n_strain_entries = 0;
    int n_node = 0;
};

// ── User must implement ────────────────────────────────────────────────────

Config get_config();
double stf_func(double t_s);
void evaluate_vp(std::size_t n, const double* x, const double* y, const double* z, double* r);
void evaluate_vs(std::size_t n, const double* x, const double* y, const double* z, double* r);
void evaluate_density(std::size_t n, const double* x, const double* y, const double* z, double* r);

// ── Framework utilities ─────────────────────────────────────────────────────

void evaluate_stf_array(double dt, int nsteps, std::vector<double>& times,
                        std::vector<double>& values);
SourceResult locate_source(const Config& cfg, const double* gll_coords_flat, int n_cell, int ngll,
                           const int64_t* cell_to_surface, int n_surface,
                           const int64_t* boundary_tag, const int* is_pml);
StationLocationResult locate_stations(const std::vector<StationSpec>& stations,
                                      const double* gll_coords_flat, const double* vp_flat,
                                      const double* vs_flat, const double* density_flat,
                                      int n_cell, int ngll, const int* is_pml);
void compute_cpml_profiles(const double* gll_coords_flat, int n_cell, int ngll, const int* is_pml,
                           const int* pml_regions, const double* domain_bounds,
                           const double* pml_widths, const double* vp_flat, double f0_hz,
                           std::vector<double>& K_store, std::vector<double>& d_store,
                           std::vector<double>& alpha_store);
void compute_cpml_coefficients(int n_cell, int ngll, const int* pml_regions, double solver_dt,
                               const std::vector<double>& K_store,
                               const std::vector<double>& d_store,
                               const std::vector<double>& alpha_store,
                               std::vector<double>& coefficient_alpha,
                               std::vector<double>& coefficient_beta,
                               std::vector<double>& coefficient_acceleration,
                               std::vector<double>& coefficient_strain);
void apply_cpml_mass_correction(int n_cell, int ngll, const int* pml_regions, double solver_dt,
                                const std::vector<double>& K_store,
                                const std::vector<double>& d_store, std::vector<double>& mass);

// ── METIS partition + global node numbering ──
void partition_metis(const char* model_path, int n_ranks);
void compute_global_node_ids(const char* model_path, int ngll);
double write_partition_files(const char* model_path, const Config& cfg,
                             const std::vector<int32_t>& element_to_rank);

// ── config.h5 writer ──
void write_config_h5(const char* config_path, const Config& cfg, double solver_dt,
                     int snapshot_stride, int nsteps, const std::vector<double>& stf_t,
                     const std::vector<double>& stf_values, const SourceResult& src_result,
                     const double* domain_bounds, int nz_elements, double record_depth_actual_m,
                     const StationLocationResult* station_result = nullptr,
                     int wavefield_stride = -1, int station_stride = 0);

}  // namespace gf
