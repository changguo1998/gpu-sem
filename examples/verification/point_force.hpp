#pragma once

// Include in exactly one case translation unit after defining benchmark::material.
namespace sem {

double stf_func(double time_s) {
    constexpr double pi = 3.141592653589793;
    const double phase = pi * (time_s - benchmark::peak_time_s);
    return benchmark::amplitude_n * (1 - 2 * phase * phase) * std::exp(-phase * phase);
}

void evaluate_stf_array(double solver_dt, int nsteps, std::vector<double>& times,
                        std::vector<double>& values) {
    times.resize(nsteps);
    values.resize(nsteps);
    for (int step = 0; step < nsteps; ++step) {
        times[step] = step * solver_dt;
        values[step] = stf_func(times[step]);
    }
}

void evaluate_vp(std::size_t count, const double*, const double*, const double* depth_m,
                 double* result) {
    for (std::size_t index = 0; index < count; ++index)
        result[index] = benchmark::material(depth_m[index]).vp_m_s;
}

void evaluate_vs(std::size_t count, const double*, const double*, const double* depth_m,
                 double* result) {
    for (std::size_t index = 0; index < count; ++index)
        result[index] = benchmark::material(depth_m[index]).vs_m_s;
}

void evaluate_density(std::size_t count, const double*, const double*, const double* depth_m,
                      double* result) {
    for (std::size_t index = 0; index < count; ++index)
        result[index] = benchmark::material(depth_m[index]).density_kg_m3;
}

}  // namespace sem
