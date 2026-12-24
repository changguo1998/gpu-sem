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
    return config;
}

#include "../point_force.hpp"
