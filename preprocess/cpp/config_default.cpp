/// config_default.cpp — default implementations of sem::Config functions

#include <cmath>
#include <vector>

#include "sem_config.hpp"

namespace sem {

// ── Config ─────────────────────────────────────────────────────────────────

Config get_config() {
    Config cfg;
    cfg.title = "gpu_sem (default config)";
    return cfg;
}

// ── STF ────────────────────────────────────────────────────────────────────

double stf_func(double t_s) {
    // Ricker wavelet (second derivative of Gaussian), f0=2 Hz, t0=1.0 s
    double f0_hz = 2.0;
    double t0_s = 1.0;
    double a = M_PI * f0_hz * (t_s - t0_s);
    return 1.0e20 * (1.0 - 2.0 * a * a) * std::exp(-(a * a));
}

void evaluate_stf_array(double dt, int nsteps, std::vector<double>& times,
                        std::vector<double>& values) {
    times.resize(nsteps);
    values.resize(nsteps);
    for (int i = 0; i < nsteps; ++i) {
        times[i] = i * dt;
        values[i] = stf_func(times[i]);
    }
}

// ── Material ───────────────────────────────────────────────────────────────

void evaluate_vp(std::size_t n, const double* /*x*/, const double* /*y*/, const double* /*z*/,
                 double* result) {
    for (std::size_t i = 0; i < n; ++i)
        result[i] = 3000.0;
}

void evaluate_vs(std::size_t n, const double* /*x*/, const double* /*y*/, const double* /*z*/,
                 double* result) {
    for (std::size_t i = 0; i < n; ++i)
        result[i] = 1500.0;
}

void evaluate_density(std::size_t n, const double* /*x*/, const double* /*y*/, const double* /*z*/,
                      double* result) {
    for (std::size_t i = 0; i < n; ++i)
        result[i] = 2500.0;
}

}  // namespace sem