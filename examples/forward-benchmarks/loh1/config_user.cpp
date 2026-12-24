#include "../benchmark.hpp"

namespace gf::benchmark {

constexpr Material material(double depth_m) {
    return layered_material(depth_m);
}

}  // namespace gf::benchmark

gf::Config gf::get_config() {
    Config config = benchmark::layered("loh1_point_force");
    config.source_force_vector = {0.0, 0.0, 1.0};
    return config;
}

#include "../point_force.hpp"
