#pragma once

#include <functional>
#include <string>
#include <vector>

#include "sem/precision.hpp"

namespace sem {
struct WavefieldStepData;

struct RunOptions {
    std::string config_path = "config.h5";
    std::string partitions_dir = "partitions";
    std::string output_dir = "output";
    bool resume_mode = false;
    int effective_nprocs = 0;
    // Optional in-process initial conditions and final diagnostics for analytical tests.
    std::function<void(std::vector<Real>&, std::vector<Real>&, std::vector<Real>&,
                       std::vector<Real>&, std::vector<Real>&)>
        initialize;
    std::function<void(const WavefieldStepData&, size_t, size_t)> observe_final;
};

/// Main forward simulation driver.
///
/// Source direction/force vector, wavefield output fields, and station output
/// configuration are read directly from config_path (config.h5).
int run_forward(const RunOptions& options);

/// Shared CLI entry point for elastic and viscoelastic forward solver binaries.
int run_cli(int argc, char** argv, const char* solver_name);

}  // namespace sem
