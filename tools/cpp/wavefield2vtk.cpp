// tools/cpp/wavefield2vtk.cpp
// C++ wavefield2vtk — reads configurable wavefield_map_{r}.h5 + record_{r}_{step}.h5
// and writes coarse hexahedral cell-averaged VTK snapshots.
// HDF5 C reads stay strictly serial; cell averaging uses OpenMP.

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "h5io.hpp"
#include "topology.hpp"
#include "vtk_writer.hpp"

using namespace sem_topology;
using namespace sem_h5io;

namespace {

const char* VOIGT_LABELS[6] = {"xx", "yy", "zz", "xy", "xz", "yz"};

struct RankMap {
    int rank = -1;
    int ngll = 0;
    int n_node = 0;
    int64_t n_output_node = 0;
    std::vector<int64_t> global_cell_ids;
    std::vector<int32_t> cell2output_node;  // [n_output_cell * n_node]
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s [options]\n"
                 "  --model PATH       Model file (default: model.h5)\n"
                 "  --input-dir DIR    Solver output directory (default: output)\n"
                 "  --vtk-dir DIR      Output VTK directory (default: vtk)\n"
                 "  --step N           Convert only solver step N (default: all)\n"
                 "  --fields CSV       Subset of displacement,velocity,acceleration,strain,stress,"
                 "rotation,divergence,pressure\n"
                 "  --verbose, -v      Verbose output\n"
                 "  --help, -h         Show help\n",
                 prog);
}

std::set<std::string> parse_fields(const std::string& csv) {
    std::set<std::string> out;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty())
            continue;
        if (token != "displacement" && token != "velocity" && token != "acceleration" &&
            token != "strain" && token != "stress" && token != "rotation" &&
            token != "divergence" && token != "pressure") {
            throw std::runtime_error("Unknown field name: '" + token + "'");
        }
        out.insert(token);
    }
    return out;
}

std::vector<RankMap> load_wavefield_maps(const std::filesystem::path& input_dir) {
    std::regex re("^wavefield_map_(\\d+)\\.h5$");
    std::vector<std::pair<int, std::filesystem::path>> found;
    for (const auto& entry : std::filesystem::directory_iterator(input_dir)) {
        if (!entry.is_regular_file())
            continue;
        std::string name = entry.path().filename().string();
        std::smatch match;
        if (std::regex_match(name, match, re))
            found.emplace_back(std::stoi(match[1].str()), entry.path());
    }
    std::sort(found.begin(), found.end(),
              [](const auto& left, const auto& right) { return left.first < right.first; });
    if (found.empty()) {
        throw std::runtime_error("No wavefield_map_*.h5 files found in " + input_dir.string());
    }

    std::vector<RankMap> maps;
    for (const auto& [rank, path] : found) {
        H5File file(path.string());
        RankMap rmap;
        rmap.rank = rank;
        rmap.ngll = read_attr_int32_group(file.id(), ".", "ngll");
        rmap.n_node = rmap.ngll * rmap.ngll * rmap.ngll;
        rmap.n_output_node = read_attr_int32_group(file.id(), ".", "n_output_node");
        const int n_output_cell = read_attr_int32_group(file.id(), ".", "n_output_cell");
        if (n_output_cell > 0) {
            rmap.global_cell_ids = read_int64_1d(file.id(), "output_cell_global_ids");
            std::vector<hsize_t> map_shape;
            rmap.cell2output_node = read_int32_nd(file.id(), "output_cell2output_node", map_shape);
            if (static_cast<int>(rmap.global_cell_ids.size()) != n_output_cell ||
                map_shape.size() != 2 || static_cast<int>(map_shape[0]) != n_output_cell ||
                static_cast<int>(map_shape[1]) != rmap.n_node) {
                throw std::runtime_error("Corrupt wavefield map: " + path.string());
            }
        }
        maps.push_back(std::move(rmap));
    }
    return maps;
}

std::vector<int> discover_steps(const std::filesystem::path& input_dir) {
    std::regex re("^record_(\\d+)_(\\d+)\\.h5$");
    std::set<int> steps;
    for (const auto& entry : std::filesystem::directory_iterator(input_dir)) {
        if (!entry.is_regular_file())
            continue;
        std::string name = entry.path().filename().string();
        std::smatch match;
        if (std::regex_match(name, match, re))
            steps.insert(std::stoi(match[2].str()));
    }
    return std::vector<int>(steps.begin(), steps.end());
}

std::vector<float> read_field_3d_float(hid_t file_id, const std::string& name,
                                       int64_t expected_nodes, int expected_comp) {
    hid_t dset = H5Dopen2(file_id, name.c_str(), H5P_DEFAULT);
    if (dset < 0)
        throw std::runtime_error("Cannot open dataset: " + name);
    hid_t space = H5Dget_space(dset);
    int ndims = H5Sget_simple_extent_ndims(space);
    if (ndims != 3) {
        H5Sclose(space);
        H5Dclose(dset);
        throw std::runtime_error("Expected 3D nodal dataset for " + name);
    }
    hsize_t dims[3];
    H5Sget_simple_extent_dims(space, dims, nullptr);
    H5Sclose(space);
    if (dims[0] != 1 || static_cast<int64_t>(dims[1]) != expected_nodes ||
        static_cast<int>(dims[2]) != expected_comp) {
        H5Dclose(dset);
        throw std::runtime_error("Unexpected shape for nodal dataset " + name);
    }
    std::vector<float> buffer(static_cast<size_t>(dims[1] * dims[2]));
    if (H5Dread(dset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data()) < 0) {
        H5Dclose(dset);
        throw std::runtime_error("H5Dread failed for " + name);
    }
    H5Dclose(dset);
    return buffer;
}

std::vector<float> read_field_4d_float(hid_t file_id, const std::string& name,
                                       int64_t expected_cells, int expected_nodes,
                                       int expected_comp) {
    hid_t dset = H5Dopen2(file_id, name.c_str(), H5P_DEFAULT);
    if (dset < 0)
        throw std::runtime_error("Cannot open dataset: " + name);
    hid_t space = H5Dget_space(dset);
    int ndims = H5Sget_simple_extent_ndims(space);
    if (ndims != 4) {
        H5Sclose(space);
        H5Dclose(dset);
        throw std::runtime_error("Expected 4D dataset for " + name);
    }
    hsize_t dims[4];
    H5Sget_simple_extent_dims(space, dims, nullptr);
    H5Sclose(space);
    if (dims[0] != 1 || static_cast<int64_t>(dims[1]) != expected_cells ||
        static_cast<int>(dims[2]) != expected_nodes ||
        static_cast<int>(dims[3]) != expected_comp) {
        H5Dclose(dset);
        throw std::runtime_error("Unexpected shape for dataset " + name);
    }
    std::vector<float> buffer(static_cast<size_t>(dims[1] * dims[2] * dims[3]));
    if (H5Dread(dset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data()) < 0) {
        H5Dclose(dset);
        throw std::runtime_error("H5Dread failed for " + name);
    }
    H5Dclose(dset);
    return buffer;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool verbose = false;
        std::string model_path = "model.h5";
        std::string input_dir = "output";
        std::string vtk_dir = "vtk";
        std::string fields_csv;
        int single_step = -1;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--verbose" || arg == "-v")
                verbose = true;
            else if (arg == "--model" && i + 1 < argc)
                model_path = argv[++i];
            else if (arg == "--input-dir" && i + 1 < argc)
                input_dir = argv[++i];
            else if (arg == "--vtk-dir" && i + 1 < argc)
                vtk_dir = argv[++i];
            else if (arg == "--step" && i + 1 < argc)
                single_step = std::stoi(argv[++i]);
            else if (arg == "--fields" && i + 1 < argc)
                fields_csv = argv[++i];
            else if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else {
                std::cerr << "Unknown or incomplete option: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }

        if (!std::filesystem::is_directory(input_dir)) {
            throw std::runtime_error("Input directory not found: " + input_dir);
        }
        std::set<std::string> requested_fields;
        if (!fields_csv.empty())
            requested_fields = parse_fields(fields_csv);

        std::filesystem::create_directories(vtk_dir);

        // Read mesh topology from model.h5 (serial)
        H5File model_file(model_path);
        hid_t topo_gid = H5Gopen2(model_file.id(), "topology", H5P_DEFAULT);
        if (topo_gid < 0)
            throw std::runtime_error("Missing /topology group in " + model_path);
        auto vertex_to_coord = read_float64_2d(topo_gid, "vertex_to_coord");
        auto edge_to_vertex = read_int64_2d(topo_gid, "edge_to_vertex");
        auto surface_to_edge = read_int64_2d(topo_gid, "surface_to_edge");
        auto cell_to_surface = read_int64_2d(topo_gid, "cell_to_surface");
        H5Gclose(topo_gid);

        const int64_t n_vert = static_cast<int64_t>(vertex_to_coord.size());
        const int64_t n_cell = static_cast<int64_t>(cell_to_surface.size());

        std::vector<float> is_pml(n_cell, 0.0f);
        if (dataset_exists(model_file.id(), "field/cell/is_pml")) {
            auto pml_raw = read_int32_1d(model_file.id(), "field/cell/is_pml");
            for (size_t i = 0; i < pml_raw.size() && i < static_cast<size_t>(n_cell); ++i)
                is_pml[i] = static_cast<float>(pml_raw[i]);
        }

        std::vector<float> vtx_coords_f32(n_vert * 3);
        for (int64_t i = 0; i < n_vert; ++i) {
            vtx_coords_f32[i * 3 + 0] = static_cast<float>(vertex_to_coord[i][0]);
            vtx_coords_f32[i * 3 + 1] = static_cast<float>(vertex_to_coord[i][1]);
            vtx_coords_f32[i * 3 + 2] = static_cast<float>(vertex_to_coord[i][2]);
        }

        std::vector<int32_t> hex_cells(n_cell * 9);
        std::vector<int32_t> hex_types(n_cell, 12);
#pragma omp parallel for
        for (int64_t ci = 0; ci < n_cell; ++ci) {
            auto conn =
                resolve_cell_vertices(cell_to_surface[ci].data(), surface_to_edge, edge_to_vertex);
            hex_cells[ci * 9] = 8;
            for (int j = 0; j < 8; ++j)
                hex_cells[ci * 9 + 1 + j] = static_cast<int32_t>(conn[j]);
        }

        const auto rank_maps = load_wavefield_maps(input_dir);
        std::vector<RankMap> active_maps;
        for (const auto& rm : rank_maps) {
            if (!rm.global_cell_ids.empty())
                active_maps.push_back(rm);
        }
        if (active_maps.empty())
            throw std::runtime_error("All wavefield maps contain 0 output cells");

        std::vector<int> steps;
        if (single_step >= 0)
            steps.push_back(single_step);
        else
            steps = discover_steps(input_dir);
        if (steps.empty())
            throw std::runtime_error("No record_*_*.h5 files found in " + input_dir);

        for (int step : steps) {
            std::vector<float> recorded_flag(n_cell, 0.0f);
            bool has_disp = false, has_vel = false, has_acc = false;
            bool has_strain = false, has_stress = false, has_rot = false;
            bool has_div = false, has_pres = false;
            std::vector<float> cell_disp, cell_vel, cell_acc;
            std::vector<float> cell_strain, cell_stress, cell_rot, cell_div, cell_pres;

            auto want = [&](const std::string& field) {
                return requested_fields.empty() || requested_fields.count(field) > 0;
            };

            for (const auto& rm : active_maps) {
                const std::string record_path = input_dir + "/record_" + std::to_string(rm.rank) +
                                                "_" + std::to_string(step) + ".h5";
                if (!std::filesystem::is_regular_file(record_path))
                    throw std::runtime_error("Missing record file: " + record_path);
                H5File rec_file(record_path);
                const int64_t n_out = static_cast<int64_t>(rm.global_cell_ids.size());
                const int n_node = rm.n_node;
                const double inv_node = 1.0 / static_cast<double>(n_node);

                for (int64_t c = 0; c < n_out; ++c) {
                    const int64_t gid = rm.global_cell_ids[c];
                    if (gid < 0 || gid >= n_cell)
                        throw std::runtime_error("Out-of-range global cell ID in " + record_path);
                    recorded_flag[gid] = 1.0f;
                }

                auto accumulate_nodal_field = [&](const std::string& name, int ncomp,
                                                  bool& present_flag,
                                                  std::vector<float>& cell_array) {
                    if (!want(name) || !dataset_exists(rec_file.id(), name))
                        return;
                    auto raw = read_field_3d_float(rec_file.id(), name, rm.n_output_node, ncomp);
                    if (!present_flag) {
                        cell_array.assign(static_cast<size_t>(n_cell) * ncomp, 0.0f);
                        present_flag = true;
                    }
#pragma omp parallel for
                    for (int64_t c = 0; c < n_out; ++c) {
                        const int64_t gid = rm.global_cell_ids[c];
                        const size_t map_base = static_cast<size_t>(c) * n_node;
                        for (int comp = 0; comp < ncomp; ++comp) {
                            double sum = 0.0;
                            for (int n = 0; n < n_node; ++n) {
                                const int32_t out_node = rm.cell2output_node[map_base + n];
                                sum += static_cast<double>(
                                    raw[static_cast<size_t>(out_node) * ncomp + comp]);
                            }
                            cell_array[static_cast<size_t>(gid) * ncomp + comp] =
                                static_cast<float>(sum * inv_node);
                        }
                    }
                };

                auto accumulate_element_field = [&](const std::string& name, int ncomp,
                                                    bool& present_flag,
                                                    std::vector<float>& cell_array) {
                    if (!want(name) || !dataset_exists(rec_file.id(), name))
                        return;
                    auto raw = read_field_4d_float(rec_file.id(), name, n_out, n_node, ncomp);
                    if (!present_flag) {
                        cell_array.assign(static_cast<size_t>(n_cell) * ncomp, 0.0f);
                        present_flag = true;
                    }
#pragma omp parallel for
                    for (int64_t c = 0; c < n_out; ++c) {
                        const int64_t gid = rm.global_cell_ids[c];
                        const size_t base = static_cast<size_t>(c) * n_node * ncomp;
                        for (int comp = 0; comp < ncomp; ++comp) {
                            double sum = 0.0;
                            for (int n = 0; n < n_node; ++n)
                                sum += static_cast<double>(raw[base + n * ncomp + comp]);
                            cell_array[static_cast<size_t>(gid) * ncomp + comp] =
                                static_cast<float>(sum * inv_node);
                        }
                    }
                };

                accumulate_nodal_field("displacement", 3, has_disp, cell_disp);
                accumulate_nodal_field("velocity", 3, has_vel, cell_vel);
                accumulate_nodal_field("acceleration", 3, has_acc, cell_acc);
                accumulate_element_field("strain", 6, has_strain, cell_strain);
                accumulate_element_field("stress", 6, has_stress, cell_stress);
                accumulate_element_field("rotation", 3, has_rot, cell_rot);
                accumulate_element_field("divergence", 1, has_div, cell_div);
                accumulate_element_field("pressure", 1, has_pres, cell_pres);
            }

            if (!requested_fields.empty() && !has_disp && !has_vel && !has_acc && !has_strain &&
                !has_stress && !has_rot && !has_div && !has_pres) {
                throw std::runtime_error("None of requested fields (" + fields_csv +
                                         ") found in step " + std::to_string(step));
            }

            const std::string out_path = vtk_dir + "/wavefield_" + std::to_string(step) + ".vtk";
            if (verbose)
                std::cout << "[wavefield2vtk] Writing " << out_path << "\n";
            sem_vtk::VtkWriter vtk(out_path, "wavefield snapshot (cell-averaged C++)");
            vtk.write_points(vtx_coords_f32);
            vtk.write_cells(hex_cells, hex_types);
            vtk.begin_cell_data(n_cell);
            vtk.write_scalar_field("PML_flag", is_pml);
            vtk.write_scalar_field("recorded_flag", recorded_flag);
            if (has_disp)
                vtk.write_vector_field("displacement", cell_disp);
            if (has_vel)
                vtk.write_vector_field("velocity", cell_vel);
            if (has_acc)
                vtk.write_vector_field("acceleration", cell_acc);
            if (has_rot)
                vtk.write_vector_field("rotation", cell_rot);
            if (has_div)
                vtk.write_scalar_field("divergence", cell_div);
            if (has_pres)
                vtk.write_scalar_field("pressure", cell_pres);
            if (has_strain) {
                std::vector<float> comp_buf(n_cell);
                for (int comp = 0; comp < 6; ++comp) {
                    for (int64_t ci = 0; ci < n_cell; ++ci)
                        comp_buf[ci] = cell_strain[static_cast<size_t>(ci) * 6 + comp];
                    vtk.write_scalar_field(std::string("strain_") + VOIGT_LABELS[comp], comp_buf);
                }
            }
            if (has_stress) {
                std::vector<float> comp_buf(n_cell);
                for (int comp = 0; comp < 6; ++comp) {
                    for (int64_t ci = 0; ci < n_cell; ++ci)
                        comp_buf[ci] = cell_stress[static_cast<size_t>(ci) * 6 + comp];
                    vtk.write_scalar_field(std::string("stress_") + VOIGT_LABELS[comp], comp_buf);
                }
            }
        }

        if (verbose)
            std::cout << "  Done. " << steps.size() << " file(s) written to " << vtk_dir << "/\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "[wavefield2vtk] Error: " << exc.what() << "\n";
        return 1;
    }
}
