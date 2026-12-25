// tests/test_source_force_torque.cpp — Group 2 C++ source locator harness & tests.
//
// Directly compiles preprocess/cpp/source_locator.cpp and preprocess/cpp/config_writer.cpp
// to exercise sem::locate_source (which Python cli.py stage2 does not cover).
//
// CLI mode:
//   test_source_force_torque --model <model.h5> --config-out <config.h5>
//                            --src-x X --src-y Y --src-z Z
//                            --force FX FY FZ --dt DT --nsteps N [--strict-surface]

#define CATCH_CONFIG_RUNNER
#include <hdf5.h>

#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sem/gll.hpp"
#include "sem/io.hpp"
#include "sem_config.hpp"

namespace {

template <typename T>
std::vector<T> read_h5_dataset(hid_t file_id, const char* path, std::vector<hsize_t>& dims_out) {
    hid_t dset = H5Dopen2(file_id, path, H5P_DEFAULT);
    if (dset < 0) {
        throw std::runtime_error(std::string("H5Dopen2 failed: ") + path);
    }
    hid_t space = H5Dget_space(dset);
    const int ndims = H5Sget_simple_extent_ndims(space);
    dims_out.resize(static_cast<size_t>(ndims));
    H5Sget_simple_extent_dims(space, dims_out.data(), nullptr);
    size_t total = 1;
    for (hsize_t dim : dims_out)
        total *= static_cast<size_t>(dim);
    std::vector<T> buffer(total);
    hid_t mem_type = H5T_NATIVE_DOUBLE;
    if constexpr (std::is_same_v<T, int64_t>) {
        mem_type = H5T_NATIVE_INT64;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        mem_type = H5T_NATIVE_INT32;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        mem_type = H5T_NATIVE_INT8;
    }
    if (H5Dread(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data()) < 0) {
        H5Sclose(space);
        H5Dclose(dset);
        throw std::runtime_error(std::string("H5Dread failed: ") + path);
    }
    H5Sclose(space);
    H5Dclose(dset);
    return buffer;
}

int run_cli_locate(const std::string& model_path, const std::string& config_out_path,
                   double source_x, double source_y, double source_z, double force_x,
                   double force_y, double force_z, double solver_dt, int nsteps,
                   bool strict_surface) {
    hid_t file_id = H5Fopen(model_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("Cannot open model.h5: " + model_path);
    }

    std::vector<hsize_t> coord_dims;
    auto coords = read_h5_dataset<double>(file_id, "/field/cell/coords", coord_dims);
    std::vector<hsize_t> c2s_dims;
    auto cell_to_surface =
        read_h5_dataset<int64_t>(file_id, "/topology/cell_to_surface", c2s_dims);
    std::vector<hsize_t> btag_dims;
    auto boundary_tag =
        read_h5_dataset<int64_t>(file_id, "/field/surface/boundary_tag", btag_dims);
    std::vector<hsize_t> is_pml_dims;
    auto is_pml_i8 = read_h5_dataset<int8_t>(file_id, "/field/cell/is_pml", is_pml_dims);
    H5Fclose(file_id);

    const int n_cell = static_cast<int>(coord_dims[0]);
    const int ngll = static_cast<int>(coord_dims[1]);
    const int n_surface = static_cast<int>(btag_dims[0]);
    std::vector<int> is_pml(is_pml_i8.begin(), is_pml_i8.end());

    sem::Config cfg;
    cfg.title = "group2_cpp_source_locator";
    cfg.nx_elements = 2;
    cfg.ny_elements = 2;
    cfg.lx_m = 200.0;
    cfg.ly_m = 200.0;
    cfg.lz_m = 200.0;
    cfg.polynomial_order = ngll - 1;
    cfg.output_dt_s = solver_dt;
    cfg.total_duration_s = solver_dt * nsteps;
    cfg.cfl_safety = 0.5;
    cfg.log_stride = 1;
    cfg.restart_dt_s = 0.0;
    cfg.snapshot_precision_bytes = 8;
    cfg.n_ranks = 1;
    cfg.source_x_m = source_x;
    cfg.source_y_m = source_y;
    cfg.source_z_m = strict_surface ? -1.0 : source_z;
    cfg.source_force_vector = {force_x, force_y, force_z};
    cfg.source_force_amplitude_n = 1.0;
    cfg.wavefield_output.enabled = true;
    cfg.wavefield_output.fields = {"acceleration"};
    cfg.wavefield_output.dt_s = solver_dt;
    cfg.wavefield_output.precision = "float64";
    cfg.wavefield_output.include_pml = true;
    cfg.station_output.enabled = false;

    const sem::SourceResult src_result =
        sem::locate_source(cfg, coords.data(), n_cell, ngll, cell_to_surface.data(), n_surface,
                           boundary_tag.data(), is_pml.data());

    double weight_sum = 0.0;
    for (const auto& cell_weights : src_result.weights) {
        for (double weight_val : cell_weights) {
            weight_sum += weight_val;
        }
    }

    std::vector<double> stf_t(nsteps, 0.0);
    std::vector<double> stf_values(nsteps, 0.0);
    for (int step = 0; step < nsteps; ++step) {
        stf_t[step] = step * solver_dt;
    }
    stf_values[0] = 1.0;

    const double domain_bounds[6] = {0.0, 200.0, 0.0, 200.0, 0.0, 200.0};
    sem::write_config_h5(config_out_path.c_str(), cfg, solver_dt, 1, nsteps, stf_t, stf_values,
                         src_result, domain_bounds, 2, nullptr, 1, 0);

    std::cout << std::setprecision(15) << "cpp_locate n_src_cell=" << src_result.n_src_cell
              << " weight_sum=" << weight_sum << " cell_ids=";
    for (size_t idx = 0; idx < src_result.cell_ids.size(); ++idx) {
        if (idx > 0)
            std::cout << ",";
        std::cout << src_result.cell_ids[idx];
    }
    std::cout << "\n";
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string model_path;
    std::string config_out_path;
    double source_x = 0.0;
    double source_y = 0.0;
    double source_z = 0.0;
    double force_x = 2.0;
    double force_y = -3.0;
    double force_z = 5.0;
    double solver_dt = 0.001;
    int nsteps = 2;
    bool strict_surface = false;
    bool cli_mode = false;

    for (int idx = 1; idx < argc; ++idx) {
        const std::string arg = argv[idx];
        if (arg == "--model" && idx + 1 < argc) {
            model_path = argv[++idx];
            cli_mode = true;
        } else if (arg == "--config-out" && idx + 1 < argc) {
            config_out_path = argv[++idx];
        } else if (arg == "--src-x" && idx + 1 < argc) {
            source_x = std::stod(argv[++idx]);
        } else if (arg == "--src-y" && idx + 1 < argc) {
            source_y = std::stod(argv[++idx]);
        } else if (arg == "--src-z" && idx + 1 < argc) {
            source_z = std::stod(argv[++idx]);
        } else if (arg == "--force" && idx + 3 < argc) {
            force_x = std::stod(argv[++idx]);
            force_y = std::stod(argv[++idx]);
            force_z = std::stod(argv[++idx]);
        } else if (arg == "--dt" && idx + 1 < argc) {
            solver_dt = std::stod(argv[++idx]);
        } else if (arg == "--nsteps" && idx + 1 < argc) {
            nsteps = std::stoi(argv[++idx]);
        } else if (arg == "--strict-surface") {
            strict_surface = true;
        }
    }

    if (cli_mode) {
        try {
            return run_cli_locate(model_path, config_out_path, source_x, source_y, source_z,
                                  force_x, force_y, force_z, solver_dt, nsteps, strict_surface);
        } catch (const std::exception& exc) {
            std::cerr << "ERROR: " << exc.what() << "\n";
            return 1;
        }
    }

    return Catch::Session().run(argc, argv);
}

TEST_CASE("C++ locate_source hits 1, 2, 4, 8, 4 cells with unit weight sum",
          "[source_locator][cpp]") {
    const int polynomial_order = 4;
    const int ngll = polynomial_order + 1;
    const int n_node_per_cell = ngll * ngll * ngll;
    const auto gll_pts = sem::gll_nodes(polynomial_order);
    const int n_cell = 8;
    const double cell_size = 100.0;

    std::vector<double> gll_coords(static_cast<size_t>(n_cell) * n_node_per_cell * 3, 0.0);
    std::vector<int64_t> cell_to_surface(static_cast<size_t>(n_cell) * 6, 0);
    std::vector<int64_t> boundary_tag;
    int next_surface_id = 1;
    for (int cell_z = 0; cell_z < 2; ++cell_z) {
        for (int cell_y = 0; cell_y < 2; ++cell_y) {
            for (int cell_x = 0; cell_x < 2; ++cell_x) {
                const int cell = (cell_z * 2 + cell_y) * 2 + cell_x;
                // Tag -z face (local face index 0) as free surface (tag=1) when cell_z == 0.
                if (cell_z == 0) {
                    cell_to_surface[cell * 6 + 0] = next_surface_id++;
                    boundary_tag.push_back(1);
                }
                for (int i = 0; i < ngll; ++i) {
                    for (int j = 0; j < ngll; ++j) {
                        for (int k = 0; k < ngll; ++k) {
                            const size_t offset =
                                (static_cast<size_t>(cell) * n_node_per_cell +
                                 static_cast<size_t>((i * ngll + j) * ngll + k)) *
                                3;
                            gll_coords[offset + 0] =
                                (cell_x + 0.5 * (static_cast<double>(gll_pts[i]) + 1.0)) *
                                cell_size;
                            gll_coords[offset + 1] =
                                (cell_y + 0.5 * (static_cast<double>(gll_pts[j]) + 1.0)) *
                                cell_size;
                            gll_coords[offset + 2] =
                                (cell_z + 0.5 * (static_cast<double>(gll_pts[k]) + 1.0)) *
                                cell_size;
                        }
                    }
                }
            }
        }
    }
    const std::vector<int> is_pml(n_cell, 0);

    struct CaseSpec {
        double x, y, z;
        int expected_cells;
    };
    const std::vector<CaseSpec> cases = {
        {37.0, 41.0, 63.0, 1},   {100.0, 41.0, 63.0, 2},
        {100.0, 100.0, 63.0, 4}, {100.0, 100.0, 100.0, 8},
        {100.0, 100.0, 0.0, 4},  {100.0, 100.0, -1.0, 4},  // strict surface convention
    };

    for (const auto& item : cases) {
        sem::Config cfg;
        cfg.source_x_m = item.x;
        cfg.source_y_m = item.y;
        cfg.source_z_m = item.z;
        const sem::SourceResult res = sem::locate_source(
            cfg, gll_coords.data(), n_cell, ngll, cell_to_surface.data(),
            static_cast<int>(boundary_tag.size()), boundary_tag.data(), is_pml.data());
        REQUIRE(res.n_src_cell == item.expected_cells);
        double weight_sum = 0.0;
        for (const auto& wvec : res.weights) {
            for (double wval : wvec) {
                weight_sum += wval;
            }
        }
        REQUIRE(std::abs(weight_sum - 1.0) <= 1.0e-13);
    }
}
