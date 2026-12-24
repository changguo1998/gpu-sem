#include "../benchmark.hpp"

namespace sem::benchmark {

constexpr Attenuation attenuation(double depth_m) {
    return {depth_m <= interface_depth_m ? 40.0 : 69.3, 1.0e9, 3, 2.5};
}

constexpr Material material(double depth_m) {
    return layered_material(depth_m);
}

}  // namespace sem::benchmark

sem::Config sem::get_config() {
    Config config = benchmark::layered("loh3_point_force");
    config.source_force_vector = {0.0, 0.0, 1.0};
    return config;
}

#include "../point_force.hpp"
