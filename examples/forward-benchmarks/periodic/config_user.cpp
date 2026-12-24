#include "../benchmark.hpp"

namespace sem::benchmark::periodic {

constexpr Material medium = uniform;
constexpr double side_m = 15000;
constexpr int elements_per_axis[] = {12, 24, 48};
constexpr int polynomial_order = 4;
constexpr double duration_s = 15;
constexpr double solver_steps_s[] = {0.005, 0.0025, 0.00125};
constexpr bool periodic_axes[] = {true, true, true};

struct PlaneWave {
    int signed_x_mode;
    char displacement_axis;
    double amplitude_m;
};

constexpr PlaneWave longitudinal{3, 'x', 1.0e-6};
constexpr PlaneWave transverse{-5, 'y', 1.0e-6};

}  // namespace sem::benchmark::periodic

#include <iostream>

int main() {
    using namespace sem::benchmark::periodic;
    static_assert(periodic_axes[0] && periodic_axes[1] && periodic_axes[2]);
    std::cout << side_m << " " << polynomial_order << " " << duration_s << " " << medium.vp_m_s
              << " " << medium.vs_m_s << " " << medium.density_kg_m3 << std::endl;
    for (const auto wave : {longitudinal, transverse})
        std::cout << wave.signed_x_mode << " " << wave.displacement_axis << " " << wave.amplitude_m
                  << std::endl;
    for (int count : elements_per_axis)
        std::cout << count << " ";
    std::cout << std::endl;
    for (double interval : solver_steps_s)
        std::cout << interval << " ";
    std::cout << std::endl;
}
