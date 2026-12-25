#include "../benchmark.hpp"

namespace sem::benchmark {

constexpr Attenuation bulk_loss{1.0e9, 20, 3, 1.0};

constexpr Material material(double) {
    return uniform;
}

}  // namespace sem::benchmark

sem::Config sem::get_config() {
    Config config = benchmark::box("finite_q_p", 30, 22, 22, 1000, false);
    config.source_x_m = 9500;
    config.source_y_m = config.source_z_m = 11500;
    config.source_force_vector = {1.0, 0.0, 0.0};
    config.wavefield_output.enabled = false;
    config.station_output.enabled = true;
    config.station_output.fields = benchmark::all_output_fields();
    config.station_output.dt_s = 0.01;
    config.station_output.precision = "float64";
    config.station_output.stations = {
        {"P_NEAR", config.source_x_m + 5000.0, config.source_y_m, config.source_z_m, false},
        {"P_FAR", config.source_x_m + 10000.0, config.source_y_m, config.source_z_m, false},
    };
    return config;
}

#include "../point_force.hpp"
