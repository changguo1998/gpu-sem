#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "sem_config.hpp"

namespace sem::benchmark {

struct Material {
    double vp_m_s, vs_m_s, density_kg_m3;
};

struct Attenuation {
    double q_mu, q_kappa;
    int n_sls;
    double reference_frequency_hz;
};

constexpr Material uniform{5000, 3000, 2700};
constexpr double amplitude_n = 1.0e18;
constexpr double interface_depth_m = 1000;
constexpr double peak_time_s = 1.2;

inline std::vector<std::string> all_output_fields() {
    return {"displacement", "velocity", "acceleration", "strain",
            "stress",       "rotation", "divergence",   "pressure"};
}

inline Config box(const char* title, int nx, int ny, int nz, double spacing_m, bool free_top) {
    Config config;
    config.title = title;
    config.nx_elements = nx;
    config.ny_elements = ny;
    config.lx_m = nx * spacing_m;
    config.ly_m = ny * spacing_m;
    config.lz_m = nz * spacing_m;
    config.pml_xmin = config.pml_xmax = 5;
    config.pml_ymin = config.pml_ymax = 5;
    config.pml_zmin = free_top ? 0 : 5;
    config.pml_zmax = 5;
    config.source_force_amplitude_n = amplitude_n;
    config.f0_for_pml_hz = 1.0;
    config.total_duration_s = 6.0;
    config.output_dt_s = 0.05;
    config.restart_dt_s = 0.0;
    config.storage_limit_gb = 320.0;
    config.n_ranks = 8;
    config.wavefield_output.enabled = true;
    config.wavefield_output.fields = {"displacement", "velocity"};
    config.wavefield_output.dt_s = config.output_dt_s;
    config.wavefield_output.precision = "float32";
    config.wavefield_output.include_pml = false;
    return config;
}

inline Config layered(const char* title) {
    Config config = box(title, 50, 50, 30, 500, true);
    config.source_x_m = config.source_y_m = 12500;
    config.source_z_m = 2000;
    config.station_output.enabled = true;
    config.station_output.fields = all_output_fields();
    config.station_output.dt_s = 0.01;
    config.station_output.precision = "float32";
    for (int offset_km : {2, 4, 6, 8, 10}) {
        config.station_output.stations.push_back({"R_" + std::to_string(offset_km) + "KM",
                                                  config.source_x_m + offset_km * 1000.0,
                                                  config.source_y_m, 0.0, false});
    }
    return config;
}

inline Config grazing(const char* title, int nx) {
    Config config = box(title, nx, 50, 40, 1000, false);
    config.source_x_m = config.lx_m / 2;
    config.source_y_m = 15500;
    config.source_z_m = 20500;
    config.wavefield_output.enabled = false;
    config.station_output.enabled = true;
    config.station_output.fields = all_output_fields();
    config.station_output.dt_s = 0.01;
    config.station_output.precision = "float64";
    for (int offset_km : {4, 8, 12, 16, 20}) {
        config.station_output.stations.push_back(
            {"GRAZE_" + std::to_string(offset_km) + "KM", config.source_x_m + 1000.0,
             config.source_y_m + offset_km * 1000.0, config.source_z_m, false});
    }
    return config;
}

constexpr Material layered_material(double depth_m) {
    return depth_m <= interface_depth_m ? Material{4000, 2000, 2600} : Material{6000, 3464, 2700};
}

}  // namespace sem::benchmark
