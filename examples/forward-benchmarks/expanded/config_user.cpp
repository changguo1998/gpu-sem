#include "../benchmark.hpp"

namespace gf::benchmark {

constexpr Material material(double) {
    return uniform;
}

}  // namespace gf::benchmark

gf::Config gf::get_config() {
    Config config = benchmark::grazing("grazing_expanded", 50);
    config.source_force_vector = {0.0, 0.6, 0.8};
    return config;
}

#include "../point_force.hpp"
