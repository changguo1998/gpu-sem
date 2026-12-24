/// partition_writer.cpp — build solver-ready per-rank partition files

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "debug.hpp"
#include "sem_config.hpp"
#include "sem_hdf5_helpers.hpp"

namespace sem {
namespace {

struct RankPartition {
    std::vector<int64_t> local_cell_ids;
    std::vector<int64_t> ghost_cell_ids;
    std::vector<int32_t> ghost_owners;
    std::vector<int32_t> local_cell2rank_node;
    std::vector<int32_t> local_cell2global_node;
    int n_rank_node = 0;
    std::map<int, std::vector<int32_t>> exchange_dofs;
};

void fail(const std::string& message) {
    fprintf(stderr, "ERROR: %s\n", message.c_str());
    std::exit(1);
}

void delete_link_if_present(hid_t location, const char* path) {
    if (H5Lexists(location, path, H5P_DEFAULT) > 0)
        H5Ldelete(location, path, H5P_DEFAULT);
}

hid_t create_group(hid_t location, const char* path) {
    hid_t link_properties = h5::lcpl_with_groups();
    hid_t group = H5Gcreate2(location, path, link_properties, H5P_DEFAULT, H5P_DEFAULT);
    H5Pclose(link_properties);
    if (group < 0)
        fail(std::string("cannot create HDF5 group: ") + path);
    return group;
}

void write_int_attribute(hid_t location, const char* name, int value) {
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attribute = H5Acreate2(location, name, H5T_NATIVE_INT, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attribute, H5T_NATIVE_INT, &value);
    H5Aclose(attribute);
    H5Sclose(space);
}

template <typename T>
void write_vector(hid_t location, const char* name, const std::vector<T>& values, hid_t type,
                  const std::vector<hsize_t>& dimensions) {
    if (values.empty())
        return;
    hid_t space =
        H5Screate_simple(static_cast<int>(dimensions.size()), dimensions.data(), nullptr);
    hid_t dataset = H5Dcreate2(location, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dataset < 0)
        fail(std::string("cannot create HDF5 dataset: ") + name);
    H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
    H5Dclose(dataset);
    H5Sclose(space);
}

/// Copy selected rows of an element-first dataset without changing its datatype or shape tail.
void copy_selected_dataset(hid_t source_file, const char* source_path, hid_t destination_group,
                           const char* destination_name, const std::vector<int64_t>& element_ids,
                           bool required) {
    if (H5Lexists(source_file, source_path, H5P_DEFAULT) <= 0) {
        if (required)
            fail(std::string("required dataset not found: ") + source_path);
        return;
    }

    hid_t source = H5Dopen2(source_file, source_path, H5P_DEFAULT);
    hid_t source_space = H5Dget_space(source);
    int rank = H5Sget_simple_extent_ndims(source_space);
    std::vector<hsize_t> source_dimensions(rank);
    H5Sget_simple_extent_dims(source_space, source_dimensions.data(), nullptr);
    if (rank < 1)
        fail(std::string("element dataset has no leading dimension: ") + source_path);

    hid_t file_type = H5Dget_type(source);
    hid_t native_type = H5Tget_native_type(file_type, H5T_DIR_ASCEND);
    hsize_t row_values = 1;
    for (int dimension = 1; dimension < rank; ++dimension)
        row_values *= source_dimensions[dimension];
    std::vector<unsigned char> selected_values(element_ids.size() * row_values *
                                               H5Tget_size(native_type));

    // Select all owned element rows in one HDF5 read; local IDs are globally sorted.
    H5Sselect_none(source_space);
    std::vector<hsize_t> start(rank, 0), count = source_dimensions;
    count[0] = 1;
    for (size_t local_index = 0; local_index < element_ids.size(); ++local_index) {
        int64_t global_index = element_ids[local_index];
        if (global_index < 0 || static_cast<hsize_t>(global_index) >= source_dimensions[0])
            fail(std::string("element index outside dataset: ") + source_path);
        start[0] = static_cast<hsize_t>(global_index);
        H5Sselect_hyperslab(source_space, local_index == 0 ? H5S_SELECT_SET : H5S_SELECT_OR,
                            start.data(), nullptr, count.data(), nullptr);
    }

    std::vector<hsize_t> destination_dimensions = source_dimensions;
    destination_dimensions[0] = static_cast<hsize_t>(element_ids.size());
    hid_t destination_space = H5Screate_simple(rank, destination_dimensions.data(), nullptr);
    hid_t destination = H5Dcreate2(destination_group, destination_name, file_type,
                                   destination_space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (destination < 0)
        fail(std::string("cannot create partition dataset: ") + destination_name);
    H5Dread(source, native_type, destination_space, source_space, H5P_DEFAULT,
            selected_values.data());
    H5Dwrite(destination, native_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, selected_values.data());

    H5Dclose(destination);
    H5Sclose(destination_space);
    H5Tclose(native_type);
    H5Tclose(file_type);
    H5Sclose(source_space);
    H5Dclose(source);
}

std::vector<int32_t> read_global_node_ids(hid_t model_file) {
    std::vector<int64_t> values = h5::read_int64(model_file, "partition/global_cell2global_node");
    std::vector<int32_t> result(values.size());
    for (size_t index = 0; index < values.size(); ++index)
        result[index] = static_cast<int32_t>(values[index]);
    return result;
}

/// Build local/ghost element lists from shared topology surfaces.
std::vector<RankPartition> build_rank_elements(const std::vector<int64_t>& cell_to_surface,
                                               int n_cell, int n_faces,
                                               const std::vector<int32_t>& element_to_rank,
                                               int n_ranks) {
    std::vector<RankPartition> ranks(n_ranks);
    for (int cell = 0; cell < n_cell; ++cell)
        ranks[element_to_rank[cell]].local_cell_ids.push_back(cell);

    std::map<int64_t, std::vector<int>> surface_cells;
    for (int cell = 0; cell < n_cell; ++cell) {
        for (int face = 0; face < n_faces; ++face) {
            int64_t surface = std::abs(cell_to_surface[cell * n_faces + face]);
            if (surface > 0)
                surface_cells[surface].push_back(cell);
        }
    }

    for (const auto& [surface, cells] : surface_cells) {
        (void)surface;
        for (size_t left = 0; left < cells.size(); ++left) {
            for (size_t right = left + 1; right < cells.size(); ++right) {
                int first_cell = cells[left];
                int second_cell = cells[right];
                int first_rank = element_to_rank[first_cell];
                int second_rank = element_to_rank[second_cell];
                if (first_rank == second_rank)
                    continue;
                const std::pair<int, int> additions[] = {{first_rank, second_cell},
                                                         {second_rank, first_cell}};
                for (const auto& [owner_rank, ghost_cell] : additions) {
                    auto& rank = ranks[owner_rank];
                    if (std::find(rank.ghost_cell_ids.begin(), rank.ghost_cell_ids.end(),
                                  ghost_cell) == rank.ghost_cell_ids.end()) {
                        rank.ghost_cell_ids.push_back(ghost_cell);
                        rank.ghost_owners.push_back(element_to_rank[ghost_cell]);
                    }
                }
            }
        }
    }
    return ranks;
}

/// Compact global node IDs per rank and build all co-owner exchange patterns.
void build_rank_nodes(std::vector<RankPartition>& ranks, const std::vector<int32_t>& global_nodes,
                      int n_cell, int nodes_per_cell,
                      const std::vector<int32_t>& element_to_rank) {
    int maximum_global_node =
        global_nodes.empty() ? -1 : *std::max_element(global_nodes.begin(), global_nodes.end());
    std::vector<std::set<int>> node_owner_ranks(maximum_global_node + 1);
    for (int cell = 0; cell < n_cell; ++cell) {
        int owner = element_to_rank[cell];
        const int32_t* cell_nodes = global_nodes.data() + cell * nodes_per_cell;
        for (int node = 0; node < nodes_per_cell; ++node)
            node_owner_ranks[cell_nodes[node]].insert(owner);
    }

    for (int rank_index = 0; rank_index < static_cast<int>(ranks.size()); ++rank_index) {
        auto& rank = ranks[rank_index];
        std::vector<int32_t> compact_global_nodes;
        for (int64_t cell : rank.local_cell_ids) {
            const int32_t* cell_nodes = global_nodes.data() + cell * nodes_per_cell;
            compact_global_nodes.insert(compact_global_nodes.end(), cell_nodes,
                                        cell_nodes + nodes_per_cell);
        }
        for (int64_t cell : rank.ghost_cell_ids) {
            const int32_t* cell_nodes = global_nodes.data() + cell * nodes_per_cell;
            compact_global_nodes.insert(compact_global_nodes.end(), cell_nodes,
                                        cell_nodes + nodes_per_cell);
        }
        std::sort(compact_global_nodes.begin(), compact_global_nodes.end());
        compact_global_nodes.erase(
            std::unique(compact_global_nodes.begin(), compact_global_nodes.end()),
            compact_global_nodes.end());
        rank.n_rank_node = static_cast<int>(compact_global_nodes.size());

        std::map<int, std::vector<std::pair<int32_t, int32_t>>> shared_nodes;
        for (int64_t cell : rank.local_cell_ids) {
            const int32_t* cell_nodes = global_nodes.data() + cell * nodes_per_cell;
            for (int node = 0; node < nodes_per_cell; ++node) {
                int32_t global_node = cell_nodes[node];
                int32_t compact_node = static_cast<int32_t>(
                    std::lower_bound(compact_global_nodes.begin(), compact_global_nodes.end(),
                                     global_node) -
                    compact_global_nodes.begin());
                rank.local_cell2global_node.push_back(global_node);
                rank.local_cell2rank_node.push_back(compact_node);
                for (int other_rank : node_owner_ranks[global_node]) {
                    if (other_rank != rank_index)
                        shared_nodes[other_rank].emplace_back(global_node, compact_node);
                }
            }
        }

        for (auto& [other_rank, nodes] : shared_nodes) {
            std::sort(nodes.begin(), nodes.end());
            nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
            auto& dofs = rank.exchange_dofs[other_rank];
            dofs.reserve(nodes.size() * 3);
            for (const auto& [global_node, compact_node] : nodes) {
                (void)global_node;
                dofs.push_back(compact_node * 3);
                dofs.push_back(compact_node * 3 + 1);
                dofs.push_back(compact_node * 3 + 2);
            }
        }
    }
}

void expose_field_cell_group(hid_t model_file) {
    delete_link_if_present(model_file, "field/cell");
    if (H5Lcreate_hard(model_file, "/field/element", model_file, "/field/cell", H5P_DEFAULT,
                       H5P_DEFAULT) < 0)
        fail("cannot create /field/cell hard link");
}

void write_one_partition(hid_t model_file, const std::filesystem::path& path,
                         const RankPartition& rank, const std::vector<int32_t>& element_to_rank,
                         int n_ranks, int ngll) {
    hid_t partition_file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (partition_file < 0)
        fail("cannot create partition file: " + path.string());
    hid_t field_cell = create_group(partition_file, "field/cell");

    const char* required_fields[] = {"coords", "dxi_dx",  "jacobian", "mass", "vp",
                                     "vs",     "density", "lambda",   "mu",   "damping"};
    for (const char* field : required_fields) {
        std::string source_path = std::string("field/element/") + field;
        copy_selected_dataset(model_file, source_path.c_str(), field_cell, field,
                              rank.local_cell_ids, true);
    }
    const std::pair<const char*, const char*> optional_fields[] = {
        {"is_pml", "is_pml"},
        {"pml_region", "pml_region"},
        {"cpml_K", "pml_K"},
        {"cpml_d", "pml_d"},
        {"cpml_alpha", "pml_alpha"},
        {"pml_coef_alpha", "pml_coef_alpha"},
        {"pml_coef_beta", "pml_coef_beta"},
        {"pml_coef_abar", "pml_coef_abar"},
        {"pml_coef_strain", "pml_coef_strain"},
        {"tau_sigma", "tau_sigma"},
        {"tau_epsilon_mu", "tau_epsilon_mu"},
        {"tau_epsilon_kappa", "tau_epsilon_kappa"},
        {"q_mu", "q_mu"},
        {"q_kappa", "q_kappa"},
    };
    for (const auto& [source_name, destination_name] : optional_fields) {
        std::string source_path = std::string("field/element/") + source_name;
        copy_selected_dataset(model_file, source_path.c_str(), field_cell, destination_name,
                              rank.local_cell_ids, false);
    }

    write_vector(field_cell, "local_cell2rank_node", rank.local_cell2rank_node, H5T_NATIVE_INT32,
                 {rank.local_cell_ids.size(), static_cast<hsize_t>(ngll),
                  static_cast<hsize_t>(ngll), static_cast<hsize_t>(ngll)});
    write_vector(field_cell, "local_cell2global_node", rank.local_cell2global_node,
                 H5T_NATIVE_INT32,
                 {rank.local_cell_ids.size(), static_cast<hsize_t>(ngll),
                  static_cast<hsize_t>(ngll), static_cast<hsize_t>(ngll)});
    write_int_attribute(field_cell, "n_rank_node", rank.n_rank_node);
    H5Gclose(field_cell);

    hid_t field_surface = create_group(partition_file, "field/surface");
    std::vector<hsize_t> boundary_dimensions =
        h5::get_dims(model_file, "field/surface/boundary_tag");
    std::vector<int64_t> boundary_indices(boundary_dimensions[0]);
    std::iota(boundary_indices.begin(), boundary_indices.end(), 0);
    copy_selected_dataset(model_file, "field/surface/boundary_tag", field_surface, "boundary_tag",
                          boundary_indices, true);
    H5Gclose(field_surface);

    hid_t partition_group = create_group(partition_file, "partition");
    write_int_attribute(partition_group, "n_ranks", n_ranks);
    write_vector(partition_group, "element_to_rank", element_to_rank, H5T_NATIVE_INT32,
                 {element_to_rank.size()});
    write_vector(partition_group, "local_cell_ids", rank.local_cell_ids, H5T_NATIVE_INT64,
                 {rank.local_cell_ids.size()});
    write_vector(partition_group, "ghost_cell_ids", rank.ghost_cell_ids, H5T_NATIVE_INT64,
                 {rank.ghost_cell_ids.size()});
    write_vector(partition_group, "ghost_owners", rank.ghost_owners, H5T_NATIVE_INT32,
                 {rank.ghost_owners.size()});
    if (!rank.exchange_dofs.empty()) {
        hid_t exchange_group = create_group(partition_group, "exchange");
        for (const auto& [neighbor, dofs] : rank.exchange_dofs) {
            std::string neighbor_name = "neighbor_" + std::to_string(neighbor);
            hid_t neighbor_group = create_group(exchange_group, neighbor_name.c_str());
            write_vector(neighbor_group, "send_dof", dofs, H5T_NATIVE_INT32, {dofs.size()});
            write_vector(neighbor_group, "recv_dof", dofs, H5T_NATIVE_INT32, {dofs.size()});
            H5Gclose(neighbor_group);
        }
        H5Gclose(exchange_group);
    }
    H5Gclose(partition_group);
    H5Fclose(partition_file);
}

}  // namespace

void write_partition_files(const char* model_path, const Config& cfg,
                           const std::vector<int32_t>& element_to_rank) {
    SEM_PREPROCESS_DEBUG_LOG("=== Writing solver partitions ===\n");
    hid_t model_file = h5::open_or_fail(model_path, H5F_ACC_RDWR);
    std::vector<hsize_t> coordinate_dimensions = h5::get_dims(model_file, "field/element/coords");
    int n_cell = static_cast<int>(coordinate_dimensions[0]);
    int ngll = static_cast<int>(coordinate_dimensions[1]);
    int nodes_per_cell = ngll * ngll * ngll;
    if (static_cast<int>(element_to_rank.size()) != n_cell)
        fail("element_to_rank size does not match n_cell");
    for (int32_t rank : element_to_rank) {
        if (rank < 0 || rank >= cfg.n_ranks)
            fail("element_to_rank contains an invalid rank");
    }

    std::vector<int64_t> cell_to_surface = h5::read_int64(model_file, "topology/cell_to_surface");
    std::vector<hsize_t> surface_dimensions = h5::get_dims(model_file, "topology/cell_to_surface");
    std::vector<int32_t> global_nodes = read_global_node_ids(model_file);

    std::vector<RankPartition> ranks =
        build_rank_elements(cell_to_surface, n_cell, static_cast<int>(surface_dimensions[1]),
                            element_to_rank, cfg.n_ranks);
    build_rank_nodes(ranks, global_nodes, n_cell, nodes_per_cell, element_to_rank);

    h5::write_int32(model_file, "field/element/global_cell2global_node", global_nodes,
                    {static_cast<hsize_t>(n_cell), static_cast<hsize_t>(ngll),
                     static_cast<hsize_t>(ngll), static_cast<hsize_t>(ngll)});
    expose_field_cell_group(model_file);

    std::filesystem::path partition_directory =
        std::filesystem::path(model_path).parent_path() / "partitions";
    std::filesystem::create_directories(partition_directory);
    for (const auto& entry : std::filesystem::directory_iterator(partition_directory)) {
        std::string filename = entry.path().filename().string();
        constexpr const char* prefix = "partition_";
        constexpr const char* suffix = ".h5";
        if (!entry.is_regular_file() || filename.rfind(prefix, 0) != 0 ||
            filename.size() <= std::strlen(prefix) + std::strlen(suffix) ||
            filename.compare(filename.size() - std::strlen(suffix), std::strlen(suffix), suffix) !=
                0)
            continue;
        std::string rank_text = filename.substr(
            std::strlen(prefix), filename.size() - std::strlen(prefix) - std::strlen(suffix));
        if (std::all_of(rank_text.begin(), rank_text.end(),
                        [](unsigned char character) { return std::isdigit(character); }))
            std::filesystem::remove(entry.path());
    }
    for (int rank = 0; rank < cfg.n_ranks; ++rank) {
        if (ranks[rank].local_cell_ids.empty())
            fail("METIS produced an empty rank " + std::to_string(rank));
        std::filesystem::path partition_path =
            partition_directory / ("partition_" + std::to_string(rank) + ".h5");
        write_one_partition(model_file, partition_path, ranks[rank], element_to_rank, cfg.n_ranks,
                            ngll);
        SEM_PREPROCESS_DEBUG_LOG("  rank %d: %zu cells, %d nodes\n", rank,
                                 ranks[rank].local_cell_ids.size(), ranks[rank].n_rank_node);
    }

    H5Fclose(model_file);
}

}  // namespace sem
