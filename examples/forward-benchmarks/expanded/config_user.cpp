#include "../benchmark.hpp"

namespace sem::benchmark {

constexpr Material material(double) {
    return uniform;
}

}  // namespace sem::benchmark

sem::Config sem::get_config() {
    Config config = benchmark::grazing("grazing_expanded", 50);
    config.source_force_vector = {0.0, 0.6, 0.8};
    return config;
}

#include "../point_force.hpp"
