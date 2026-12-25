/// C++ preprocessing configuration for the large layered half-space test.

#include <cmath>
#include <cstdlib>
#include <vector>

#include "sem_config.hpp"

namespace sem {

Config get_config() {
    Config config;
    config.title = "layered_50x50x25_source_depth";
    config.nx_elements = 50;
    config.ny_elements = 50;
    config.lx_m = 50000.0;
    config.ly_m = 50000.0;
    config.lz_m = 25000.0;
    config.polynomial_order = 4;
    config.output_dt_s = 0.05;
    config.total_duration_s = 10.0;
    config.cfl_safety = 0.5;
    config.log_stride = 100;
    config.restart_dt_s = 0.0;
    config.snapshot_precision_bytes = 4;
    config.storage_limit_gb = 320.0;
    config.n_ranks = 16;
    config.pml_xmin = 5;
    config.pml_xmax = 5;
    config.pml_ymin = 5;
    config.pml_ymax = 5;
    config.pml_zmax = 5;
    config.source_x_m = 18500.0;
    config.source_y_m = 25500.0;
    const char* source_depth = std::getenv("SEM_SOURCE_DEPTH_M");
    config.source_z_m = source_depth == nullptr ? 100.0 : std::strtod(source_depth, nullptr);
    config.source_force_vector = {0.0, 0.0, 1.0};
    config.source_force_amplitude_n = 1.0e20;
    config.f0_for_pml_hz = 1.0;
    config.wavefield_output.enabled = false;
    config.station_output.enabled = true;
    config.station_output.fields = {"displacement", "velocity", "acceleration", "strain",
                                    "stress",       "rotation", "divergence",   "pressure"};
    config.station_output.dt_s = config.output_dt_s;
    config.station_output.precision = "float32";
    config.station_output.stations = {
        {"OFF_2000M", config.source_x_m + 2000.0, config.source_y_m, 0.0, false},
        {"OFF_5000M", config.source_x_m + 5000.0, config.source_y_m, 0.0, false},
        {"OFF_8000M", config.source_x_m + 8000.0, config.source_y_m, 0.0, false},
        {"OFF_11000M", config.source_x_m + 11000.0, config.source_y_m, 0.0, false},
        {"OFF_14000M", config.source_x_m + 14000.0, config.source_y_m, 0.0, false},
    };
    return config;
}

double stf_func(double time_s) {
    constexpr double frequency_hz = 1.0;
    constexpr double peak_time_s = 1.0;
    const double phase = M_PI * frequency_hz * (time_s - peak_time_s);
    return 1.0e20 * (1.0 - 2.0 * phase * phase) * std::exp(-(phase * phase));
}

void evaluate_stf_array(double dt, int nsteps, std::vector<double>& times,
                        std::vector<double>& values) {
    times.resize(nsteps);
    values.resize(nsteps);
    for (int step = 0; step < nsteps; ++step) {
        times[step] = step * dt;
        values[step] = stf_func(times[step]);
    }
}

void evaluate_vp(std::size_t count, const double*, const double*, const double* depth_m,
                 double* result) {
    for (std::size_t index = 0; index < count; ++index)
        result[index] = depth_m[index] <= 1000.0 + 1.0e-6 ? 4000.0 : 5000.0;
}

void evaluate_vs(std::size_t count, const double*, const double*, const double* depth_m,
                 double* result) {
    for (std::size_t index = 0; index < count; ++index)
        result[index] = depth_m[index] <= 1000.0 + 1.0e-6 ? 2500.0 : 3000.0;
}

void evaluate_density(std::size_t count, const double*, const double*, const double* depth_m,
                      double* result) {
    for (std::size_t index = 0; index < count; ++index)
        result[index] = depth_m[index] <= 1000.0 + 1.0e-6 ? 2500.0 : 2700.0;
}

}  // namespace sem
