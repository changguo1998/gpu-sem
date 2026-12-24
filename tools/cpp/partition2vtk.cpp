// tools/cpp/partition2vtk.cpp
// C++ accelerated partition2vtk — reads model.h5 + partitions/*.h5,
// writes per-rank VTK files with OpenMP parallelism.
// HDF5 is NOT thread-safe: all reads serial, VTK write parallel.

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include "h5io.hpp"
#include "topology.hpp"
#include "vtk_writer.hpp"

using namespace gf_topology;
using namespace gf_h5io;

static void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s [--verbose] [--model MODEL.H5] [--partitions-dir DIR] "
                 "[--vtk-dir DIR]\n",
                 prog);
}

struct RankData {
    int rank = -1;
    int64_t n_local = 0;
    std::vector<int64_t> local_eids;
    std::vector<int64_t> local_conn;  // [n_local, 8]
    std::map<std::string, std::vector<float>> cell_fields;
};

int main(int argc, char** argv) {
    bool verbose = false;
    std::string model_path = "model.h5";
    std::string part_dir = "partitions";
    std::string vtk_dir = "vtk";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--verbose" || arg == "-v")
            verbose = true;
        else if (arg == "--model" && i + 1 < argc)
            model_path = argv[++i];
        else if (arg == "--partitions-dir" && i + 1 < argc)
            part_dir = argv[++i];
        else if (arg == "--vtk-dir" && i + 1 < argc)
            vtk_dir = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    std::filesystem::create_directories(vtk_dir);

    // ── Read global topology ────────────────────────────────────
    std::cout << "[partition_to_vtk] Reading " << model_path << "\n";
    H5File fm(model_path);
    hid_t topo_gid = H5Gopen2(fm.id(), "topology", H5P_DEFAULT);
    if (topo_gid < 0) {
        std::cerr << "Error: no /topology group\n";
        return 1;
    }
    auto vertex_to_coord = read_float64_2d(topo_gid, "vertex_to_coord");
    int64_t n_vert = static_cast<int64_t>(vertex_to_coord.size());
    auto edge_to_vertex = read_int64_2d(topo_gid, "edge_to_vertex");
    auto surface_to_edge = read_int64_2d(topo_gid, "surface_to_edge");
    auto cell_to_surface = read_int64_2d(topo_gid, "cell_to_surface");
    H5Gclose(topo_gid);
    int64_t n_cell = static_cast<int64_t>(cell_to_surface.size());

    std::vector<int8_t> is_pml_global(n_cell, 0);
    if (dataset_exists(fm.id(), "field/cell/is_pml")) {
        auto pml = read_int32_1d(fm.id(), "field/cell/is_pml");
        for (size_t i = 0; i < pml.size() && i < static_cast<size_t>(n_cell); ++i)
            is_pml_global[i] = static_cast<int8_t>(pml[i]);
    }

    std::cout << "  Global cells: " << n_cell << ", vertices: " << n_vert << "\n";

    // ── Scan partition files sorted by integer rank ─────────────
    if (!std::filesystem::is_directory(part_dir)) {
        std::cerr << "Error: partitions directory not found: " << part_dir << "\n";
        return 1;
    }
    std::regex re("^partition_(\\d+)\\.h5$");
    std::vector<std::pair<int, std::filesystem::path>> part_files;
    for (const auto& entry : std::filesystem::directory_iterator(part_dir)) {
        if (!entry.is_regular_file())
            continue;
        std::string name = entry.path().filename().string();
        std::smatch match;
        if (std::regex_match(name, match, re)) {
            part_files.emplace_back(std::stoi(match[1].str()), entry.path());
        }
    }
    std::sort(part_files.begin(), part_files.end(),
              [](const auto& left, const auto& right) { return left.first < right.first; });
    if (part_files.empty()) {
        std::cerr << "Error: no partition_*.h5 files found in " << part_dir << "\n";
        return 1;
    }
    if (verbose)
        std::cout << "[partition_to_vtk] Found " << part_files.size() << " partition files\n";

    // ── Serial read: all partition data ─────────────────────────
    std::vector<float> vtx_coords(n_vert * 3);
    for (int64_t i = 0; i < n_vert; ++i) {
        vtx_coords[i * 3 + 0] = static_cast<float>(vertex_to_coord[i][0]);
        vtx_coords[i * 3 + 1] = static_cast<float>(vertex_to_coord[i][1]);
        vtx_coords[i * 3 + 2] = static_cast<float>(vertex_to_coord[i][2]);
    }

    std::vector<RankData> rank_data(part_files.size());
    bool had_error = false;
    for (size_t fi = 0; fi < part_files.size(); ++fi) {
        const int rank = part_files[fi].first;
        const auto& path = part_files[fi].second;
        auto& rd = rank_data[fi];
        rd.rank = rank;

        try {
            H5File fp(path.string());
            auto local_zero = read_int64_1d(fp.id(), "partition/local_cell_ids");
            rd.local_eids.assign(local_zero.begin(), local_zero.end());
            rd.n_local = static_cast<int64_t>(rd.local_eids.size());

            rd.local_conn.resize(rd.n_local * 8);
            for (int64_t li = 0; li < rd.n_local; ++li) {
                int64_t gid = rd.local_eids[li];
                auto conn = resolve_cell_vertices(cell_to_surface[gid].data(), surface_to_edge,
                                                  edge_to_vertex);
                for (int j = 0; j < 8; ++j)
                    rd.local_conn[li * 8 + j] = conn[j];
            }

            rd.cell_fields["PML_flag"].resize(rd.n_local);
            rd.cell_fields["Rank"].assign(rd.n_local, static_cast<float>(rank));
            for (int64_t li = 0; li < rd.n_local; ++li) {
                int64_t gid = rd.local_eids[li];
                rd.cell_fields["PML_flag"][li] = static_cast<float>(is_pml_global[gid]);
            }
            if (dataset_exists(fp.id(), "field/cell/tile_index")) {
                auto tile = read_int64_1d(fp.id(), "field/cell/tile_index");
                if (static_cast<int64_t>(tile.size()) == rd.n_local) {
                    auto& tf = rd.cell_fields["Tile_Index"];
                    tf.resize(rd.n_local);
                    for (int64_t li = 0; li < rd.n_local; ++li)
                        tf[li] = static_cast<float>(tile[li]);
                }
            }

            if (verbose)
                std::cout << "  [" << path.filename().string() << "] " << rd.n_local
                          << " elements\n";
        } catch (const std::exception& exc) {
            std::cerr << "Error reading " << path.string() << ": " << exc.what() << "\n";
            had_error = true;
        }
    }
    if (had_error)
        return 1;

// ── Parallel VTK write ──────────────────────────────────────
#pragma omp parallel for reduction(| : had_error)
    for (size_t fi = 0; fi < rank_data.size(); ++fi) {
        const auto& rd = rank_data[fi];
        std::string out_path = vtk_dir + "/partition_" + std::to_string(rd.rank) + ".vtk";
        try {
            gf_vtk::VtkWriter vtk(out_path, "partition file converted to VTK (C++)");
            vtk.write_points(vtx_coords);

            int64_t n_cells = rd.n_local;
            std::vector<int32_t> hex_cells(n_cells * 9);
            for (int64_t ci = 0; ci < n_cells; ++ci) {
                hex_cells[ci * 9] = 8;
                for (int j = 0; j < 8; ++j)
                    hex_cells[ci * 9 + 1 + j] = static_cast<int32_t>(rd.local_conn[ci * 8 + j]);
            }
            std::vector<int32_t> hex_types(n_cells, 12);
            vtk.write_cells(hex_cells, hex_types);

            vtk.begin_cell_data(n_cells);
            for (const auto& kv : rd.cell_fields)
                vtk.write_scalar_field(kv.first, kv.second);
        } catch (const std::exception& exc) {
#pragma omp critical
            std::cerr << "Error writing " << out_path << ": " << exc.what() << "\n";
            had_error = true;
        }
    }
    if (had_error)
        return 1;

    std::cout << "[partition_to_vtk] Done.\n";
    return 0;
}
