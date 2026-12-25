// tools/cpp/wavefield2vtk_detail.cpp
// C++ wavefield2vtk_detail — writes unmerged high-order GLL sub-hexahedra VTK
// snapshots from wavefield_map_{r}.h5 + record_{r}_{step}.h5.
// Preserves exact element-local strain discontinuities across interfaces.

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
    if (found.empty())
        throw std::runtime_error("No wavefield_map_*.h5 files found in " + input_dir.string());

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
                static_cast<int>(map_shape[1]) != rmap.n_node)
                throw std::runtime_error("Corrupt wavefield map: " + path.string());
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

        if (!std::filesystem::is_directory(input_dir))
            throw std::runtime_error("Input directory not found: " + input_dir);
        std::set<std::string> requested_fields;
        if (!fields_csv.empty())
            requested_fields = parse_fields(fields_csv);

        std::filesystem::create_directories(vtk_dir);

        // Read GLL coordinates and optional is_pml from model.h5 (serial)
        H5File model_file(model_path);
        const std::string coords_path = dataset_exists(model_file.id(), "field/cell/coords")
                                            ? "field/cell/coords"
                                            : "field/element/coords";
        std::vector<hsize_t> coord_shape;
        auto model_coords = read_float64_nd(model_file.id(), coords_path, coord_shape);
        if (coord_shape.size() != 5 || coord_shape[4] != 3)
            throw std::runtime_error("Expected [n_cell, ngll, ngll, ngll, 3] for " + coords_path);
        const int64_t n_cell = static_cast<int64_t>(coord_shape[0]);
        const int ngll = static_cast<int>(coord_shape[1]);
        const int n_node = ngll * ngll * ngll;

        std::vector<float> is_pml(n_cell, 0.0f);
        const std::string pml_path = dataset_exists(model_file.id(), "field/cell/is_pml")
                                         ? "field/cell/is_pml"
                                         : "field/element/is_pml";
        if (dataset_exists(model_file.id(), pml_path)) {
            auto pml_raw = read_int32_1d(model_file.id(), pml_path);
            for (size_t i = 0; i < pml_raw.size() && i < static_cast<size_t>(n_cell); ++i)
                is_pml[i] = static_cast<float>(pml_raw[i]);
        }

        const auto rank_maps = load_wavefield_maps(input_dir);
        std::vector<RankMap> active_maps;
        int64_t n_total_out_cells = 0;
        for (const auto& rm : rank_maps) {
            if (rm.global_cell_ids.empty())
                continue;
            if (rm.ngll != ngll)
                throw std::runtime_error("NGLL mismatch between model.h5 and wavefield_map");
            n_total_out_cells += static_cast<int64_t>(rm.global_cell_ids.size());
            active_maps.push_back(rm);
        }
        if (active_maps.empty())
            throw std::runtime_error("All wavefield maps contain 0 output cells");

        // Build unmerged GLL points and sub-hex connectivity
        const int64_t n_total_points = n_total_out_cells * n_node;
        const auto tmpl = build_gll_template(ngll);
        const int64_t sub_per_cell = static_cast<int64_t>(tmpl.sub_hexes.size());
        const int64_t n_total_sub = n_total_out_cells * sub_per_cell;

        std::vector<float> points_f32(static_cast<size_t>(n_total_points) * 3);
        std::vector<int32_t> sub_cells(static_cast<size_t>(n_total_sub) * 9);
        std::vector<int32_t> sub_types(static_cast<size_t>(n_total_sub), 12);
        std::vector<float> cell_id_attr(static_cast<size_t>(n_total_sub));
        std::vector<float> pml_flag_attr(static_cast<size_t>(n_total_sub));

        std::vector<int64_t> rank_cell_offsets;
        int64_t cursor = 0;
        for (const auto& rm : active_maps) {
            rank_cell_offsets.push_back(cursor);
            for (int64_t gid : rm.global_cell_ids) {
                if (gid < 0 || gid >= n_cell)
                    throw std::runtime_error("Global cell ID out of range in wavefield_map");
                const size_t src_base = static_cast<size_t>(gid) * n_node * 3;
                const size_t dst_base = static_cast<size_t>(cursor) * n_node * 3;
                for (int n = 0; n < n_node * 3; ++n)
                    points_f32[dst_base + n] = static_cast<float>(model_coords[src_base + n]);

                const int32_t point_base = static_cast<int32_t>(cursor * n_node);
                const size_t sub_base = static_cast<size_t>(cursor) * sub_per_cell;
                for (int64_t s = 0; s < sub_per_cell; ++s) {
                    const auto& hex = tmpl.sub_hexes[s];
                    const size_t conn_off = (sub_base + s) * 9;
                    sub_cells[conn_off] = 8;
                    for (int v = 0; v < 8; ++v)
                        sub_cells[conn_off + 1 + v] = point_base + static_cast<int32_t>(hex[v]);
                    cell_id_attr[sub_base + s] = static_cast<float>(gid);
                    pml_flag_attr[sub_base + s] = is_pml[gid];
                }
                ++cursor;
            }
        }

        std::vector<int> steps;
        if (single_step >= 0)
            steps.push_back(single_step);
        else
            steps = discover_steps(input_dir);
        if (steps.empty())
            throw std::runtime_error("No record_*_*.h5 files found in " + input_dir);

        auto want = [&](const std::string& field) {
            return requested_fields.empty() || requested_fields.count(field) > 0;
        };

        for (int step : steps) {
            bool has_disp = false, has_vel = false, has_acc = false;
            bool has_strain = false, has_stress = false, has_rot = false;
            bool has_div = false, has_pres = false;
            std::vector<float> pt_disp, pt_vel, pt_acc;
            std::vector<float> pt_strain, pt_stress, pt_rot, pt_div, pt_pres;

            for (size_t ri = 0; ri < active_maps.size(); ++ri) {
                const auto& rm = active_maps[ri];
                const int64_t n_out = static_cast<int64_t>(rm.global_cell_ids.size());
                const int64_t pt_offset = rank_cell_offsets[ri] * n_node;
                const std::string record_path = input_dir + "/record_" + std::to_string(rm.rank) +
                                                "_" + std::to_string(step) + ".h5";
                if (!std::filesystem::is_regular_file(record_path))
                    throw std::runtime_error("Missing record file: " + record_path);
                H5File rec_file(record_path);

                auto load_nodal_into = [&](const std::string& name, int ncomp, bool& present_flag,
                                           std::vector<float>& dst) {
                    if (!want(name) || !dataset_exists(rec_file.id(), name))
                        return;
                    auto raw = read_field_3d_float(rec_file.id(), name, rm.n_output_node, ncomp);
                    if (!present_flag) {
                        dst.assign(static_cast<size_t>(n_total_points) * ncomp, 0.0f);
                        present_flag = true;
                    }
                    const size_t total_local_pts = static_cast<size_t>(n_out) * n_node;
                    for (size_t lp = 0; lp < total_local_pts; ++lp) {
                        const size_t src = static_cast<size_t>(rm.cell2output_node[lp]) * ncomp;
                        const size_t dst_off = (static_cast<size_t>(pt_offset) + lp) * ncomp;
                        for (int comp = 0; comp < ncomp; ++comp)
                            dst[dst_off + comp] = raw[src + comp];
                    }
                };

                auto load_element_into = [&](const std::string& name, int ncomp,
                                             bool& present_flag, std::vector<float>& dst) {
                    if (!want(name) || !dataset_exists(rec_file.id(), name))
                        return;
                    auto raw = read_field_4d_float(rec_file.id(), name, n_out, n_node, ncomp);
                    if (!present_flag) {
                        dst.assign(static_cast<size_t>(n_total_points) * ncomp, 0.0f);
                        present_flag = true;
                    }
                    std::copy(raw.begin(), raw.end(),
                              dst.begin() + static_cast<size_t>(pt_offset) * ncomp);
                };

                load_nodal_into("displacement", 3, has_disp, pt_disp);
                load_nodal_into("velocity", 3, has_vel, pt_vel);
                load_nodal_into("acceleration", 3, has_acc, pt_acc);
                load_element_into("strain", 6, has_strain, pt_strain);
                load_element_into("stress", 6, has_stress, pt_stress);
                load_element_into("rotation", 3, has_rot, pt_rot);
                load_element_into("divergence", 1, has_div, pt_div);
                load_element_into("pressure", 1, has_pres, pt_pres);
            }

            if (!requested_fields.empty() && !has_disp && !has_vel && !has_acc && !has_strain &&
                !has_stress && !has_rot && !has_div && !has_pres) {
                throw std::runtime_error("None of requested fields (" + fields_csv +
                                         ") found in step " + std::to_string(step));
            }

            const std::string out_path =
                vtk_dir + "/wavefield_detail_" + std::to_string(step) + ".vtk";
            if (verbose)
                std::cout << "[wavefield2vtk_detail] Writing " << out_path << "\n";
            sem_vtk::VtkWriter vtk(out_path, "wavefield snapshot (GLL sub-hex C++)");
            vtk.write_points(points_f32);
            vtk.write_cells(sub_cells, sub_types);
            vtk.begin_cell_data(n_total_sub);
            vtk.write_scalar_field("cell_id", cell_id_attr);
            vtk.write_scalar_field("PML_flag", pml_flag_attr);
            vtk.begin_point_data(n_total_points);
            if (has_disp)
                vtk.write_vector_field("displacement", pt_disp);
            if (has_vel)
                vtk.write_vector_field("velocity", pt_vel);
            if (has_acc)
                vtk.write_vector_field("acceleration", pt_acc);
            if (has_rot)
                vtk.write_vector_field("rotation", pt_rot);
            if (has_div)
                vtk.write_scalar_field("divergence", pt_div);
            if (has_pres)
                vtk.write_scalar_field("pressure", pt_pres);
            if (has_strain) {
                std::vector<float> comp_buf(static_cast<size_t>(n_total_points));
                for (int comp = 0; comp < 6; ++comp) {
                    for (int64_t pt = 0; pt < n_total_points; ++pt)
                        comp_buf[pt] = pt_strain[static_cast<size_t>(pt) * 6 + comp];
                    vtk.write_scalar_field(std::string("strain_") + VOIGT_LABELS[comp], comp_buf);
                }
            }
            if (has_stress) {
                std::vector<float> comp_buf(static_cast<size_t>(n_total_points));
                for (int comp = 0; comp < 6; ++comp) {
                    for (int64_t pt = 0; pt < n_total_points; ++pt)
                        comp_buf[pt] = pt_stress[static_cast<size_t>(pt) * 6 + comp];
                    vtk.write_scalar_field(std::string("stress_") + VOIGT_LABELS[comp], comp_buf);
                }
            }
        }

        if (verbose)
            std::cout << "  Done. " << steps.size() << " file(s) written to " << vtk_dir << "/\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "[wavefield2vtk_detail] Error: " << exc.what() << "\n";
        return 1;
    }
}
