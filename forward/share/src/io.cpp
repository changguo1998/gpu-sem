// forward/share/src/io.cpp
#include "gf/io.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "gf/types.hpp"

namespace gf {

namespace {

// Helper: close HDF5 identifiers via RAII.
struct H5FileGuard {
    hid_t id;
    explicit H5FileGuard(hid_t i) : id(i) {}
    ~H5FileGuard() {
        if (id < 0)
            return;
        H5I_type_t type = H5Iget_type(id);
        if (type == H5I_FILE)
            H5Fclose(id);
        else if (type == H5I_GROUP)
            H5Gclose(id);
        else if (type == H5I_DATASET)
            H5Dclose(id);
        else if (type == H5I_DATASPACE)
            H5Sclose(id);
        else if (type == H5I_ATTR)
            H5Aclose(id);
        else if (type == H5I_DATATYPE)
            H5Tclose(id);
    }
    /// Return the underlying HDF5 identifier.
    hid_t get() const { return id; }
};

// Open file, throw on failure
hid_t open_read(const std::string& path) {
    hid_t fid = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (fid < 0) {
        throw std::runtime_error("H5Fopen failed: " + path);
    }
    return fid;
}

// Read a dataset given name, filling a typed vector
template <typename T>
/// Read dataset impl from HDF5.
std::vector<T> read_dataset_impl(hid_t file_id, const std::string& name) {
    hid_t dset = H5Dopen2(file_id, name.c_str(), H5P_DEFAULT);
    if (dset < 0) {
        throw std::runtime_error("H5Dopen2 failed for: " + name);
    }
    H5FileGuard dset_guard(dset);

    hid_t dspace = H5Dget_space(dset);
    if (dspace < 0) {
        throw std::runtime_error("H5Dget_space failed for: " + name);
    }
    H5FileGuard space_guard(dspace);

    int ndims = H5Sget_simple_extent_ndims(dspace);
    if (ndims < 0 || ndims > 8) {
        throw std::runtime_error("Invalid dataset rank for: " + name);
    }

    hsize_t dims[8];
    H5Sget_simple_extent_dims(dspace, dims, nullptr);
    size_t total = 1;
    for (int i = 0; i < ndims; ++i)
        total *= dims[i];

    std::vector<T> data(total);
    hid_t nat_type;
    if (std::is_same<T, float>::value) {
        nat_type = H5T_NATIVE_FLOAT;
    } else if (std::is_same<T, double>::value) {
        nat_type = H5T_NATIVE_DOUBLE;
    } else if (std::is_same<T, int64_t>::value) {
        nat_type = H5T_NATIVE_INT64;
    } else if (std::is_same<T, int32_t>::value) {
        nat_type = H5T_NATIVE_INT;
    } else if (std::is_same<T, int8_t>::value) {
        nat_type = H5T_NATIVE_INT8;
    } else {
        nat_type = H5T_NATIVE_DOUBLE;
    }

    herr_t status = H5Dread(dset, nat_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
    if (status < 0) {
        throw std::runtime_error("H5Dread failed for: " + name);
    }
    return data;
}

// Try-read a dataset; return empty vector if not found
template <typename T>
/// Read try dataset from HDF5.
std::vector<T> try_read_dataset(hid_t file_id, const std::string& name) {
    if (H5Lexists(file_id, name.c_str(), H5P_DEFAULT) > 0) {
        return read_dataset_impl<T>(file_id, name);
    }
    return {};
}

/// Read attr int from HDF5.
bool read_attr_int(hid_t loc_id, const std::string& name, int& out) {
    if (H5Aexists(loc_id, name.c_str()) <= 0)
        return false;
    hid_t attr = H5Aopen(loc_id, name.c_str(), H5P_DEFAULT);
    if (attr < 0)
        return false;
    H5FileGuard attr_guard(attr);
    return H5Aread(attr, H5T_NATIVE_INT, &out) >= 0;
}

/// Read attr double from HDF5.
bool read_attr_double(hid_t loc_id, const std::string& name, double& out) {
    if (H5Aexists(loc_id, name.c_str()) <= 0)
        return false;
    hid_t attr = H5Aopen(loc_id, name.c_str(), H5P_DEFAULT);
    if (attr < 0)
        return false;
    H5FileGuard attr_guard(attr);
    return H5Aread(attr, H5T_NATIVE_DOUBLE, &out) >= 0;
}

/// Read attr string from HDF5.
bool read_attr_string(hid_t loc_id, const std::string& name, std::string& out) {
    if (H5Aexists(loc_id, name.c_str()) <= 0)
        return false;
    hid_t attr = H5Aopen(loc_id, name.c_str(), H5P_DEFAULT);
    if (attr < 0)
        return false;
    H5FileGuard attr_guard(attr);

    hid_t type = H5Aget_type(attr);
    if (type < 0)
        return false;
    H5FileGuard type_guard(type);

    if (H5Tis_variable_str(type) > 0) {
        char* value = nullptr;
        if (H5Aread(attr, type, &value) < 0)
            return false;
        out = value ? std::string(value) : std::string();
        if (value)
            H5free_memory(value);
        return true;
    }

    size_t len = H5Tget_size(type);
    std::vector<char> buf(len + 1, '\0');
    if (H5Aread(attr, type, buf.data()) < 0)
        return false;
    out = std::string(buf.data());
    return true;
}

std::vector<std::string> read_string_dataset(hid_t loc_id, const std::string& name) {
    hid_t dset = H5Dopen2(loc_id, name.c_str(), H5P_DEFAULT);
    if (dset < 0)
        throw std::runtime_error("H5Dopen2 failed for: " + name);
    H5FileGuard dset_guard(dset);
    hid_t dspace = H5Dget_space(dset);
    if (dspace < 0)
        throw std::runtime_error("H5Dget_space failed for: " + name);
    H5FileGuard space_guard(dspace);
    hsize_t count = static_cast<hsize_t>(H5Sget_simple_extent_npoints(dspace));
    hid_t ftype = H5Dget_type(dset);
    if (ftype < 0)
        throw std::runtime_error("H5Dget_type failed for: " + name);
    H5FileGuard type_guard(ftype);

    std::vector<std::string> result;
    result.reserve(count);
    if (H5Tis_variable_str(ftype) > 0) {
        std::vector<char*> ptrs(count, nullptr);
        hid_t mtype = H5Tcopy(H5T_C_S1);
        H5Tset_size(mtype, H5T_VARIABLE);
        H5FileGuard mtype_guard(mtype);
        if (H5Dread(dset, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptrs.data()) < 0)
            throw std::runtime_error("H5Dread failed for variable string dataset: " + name);
        for (hsize_t i = 0; i < count; ++i)
            result.emplace_back(ptrs[i] ? ptrs[i] : "");
        H5Dvlen_reclaim(mtype, dspace, H5P_DEFAULT, ptrs.data());
    } else {
        size_t stride = H5Tget_size(ftype);
        std::vector<char> buf(count * stride, '\0');
        if (H5Dread(dset, ftype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()) < 0)
            throw std::runtime_error("H5Dread failed for fixed string dataset: " + name);
        for (hsize_t i = 0; i < count; ++i) {
            const char* start = buf.data() + i * stride;
            const void* nul = std::memchr(start, '\0', stride);
            const size_t len =
                nul ? static_cast<size_t>(static_cast<const char*>(nul) - start) : stride;
            result.emplace_back(start, len);
        }
    }
    return result;
}

OutputFieldMask parse_output_fields(const std::string& csv) {
    OutputFieldMask mask;
    std::stringstream stream(csv);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (token.empty())
            continue;
        if (token == "displacement")
            mask.displacement = true;
        else if (token == "velocity")
            mask.velocity = true;
        else if (token == "acceleration")
            mask.acceleration = true;
        else if (token == "strain")
            mask.strain = true;
        else
            throw std::runtime_error("Unknown output field name: '" + token + "'");
    }
    return mask;
}

}  // anonymous namespace

// --- Public API implementations ---

std::vector<gf::Real> read_dataset_double(hid_t file_id, const std::string& name) {
    return read_dataset_impl<gf::Real>(file_id, name);
}

/// Read dataset int64 from HDF5.
std::vector<int64_t> read_dataset_int64(hid_t file_id, const std::string& name) {
    return read_dataset_impl<int64_t>(file_id, name);
}

/// Read dataset int32 from HDF5.
std::vector<int32_t> read_dataset_int32(hid_t file_id, const std::string& name) {
    return read_dataset_impl<int32_t>(file_id, name);
}

/// Read dataset int from HDF5.
std::vector<int> read_dataset_int(hid_t file_id, const std::string& name) {
    // Check if dataset exists; return empty if not.
    if (H5Lexists(file_id, name.c_str(), H5P_DEFAULT) <= 0) {
        return {};
    }
    auto tmp = read_dataset_impl<int64_t>(file_id, name);
    return std::vector<int>(tmp.begin(), tmp.end());
}

/// Read partition from HDF5.
RankData read_partition(const std::string& path, int rank) {
    hid_t fid = open_read(path);
    H5FileGuard guard(fid);

    RankData data;
    data.source_partition_start = rank;
    data.source_partition_count = 1;

    // --- Read element counts ---
    auto local_ids = read_dataset_int64(fid, "/partition/local_cell_ids");
    auto ghost_ids = try_read_dataset<int64_t>(fid, "/partition/ghost_cell_ids");
    auto ghost_owners = try_read_dataset<int32_t>(fid, "/partition/ghost_owners");

    data.n_local_cell = static_cast<int>(local_ids.size());
    data.n_ghost_cell = static_cast<int>(ghost_ids.size());
    data.n_total_cell = data.n_local_cell + data.n_ghost_cell;

    data.local_cell_ids = local_ids;
    data.ghost_cell_ids = ghost_ids;
    data.ghost_owners = ghost_owners;

    // --- Derive NGLL from array shape ---
    // coords has shape [n_elem, NGLL, NGLL, NGLL, 3]
    {
        hid_t dset = H5Dopen2(fid, "/field/cell/coords", H5P_DEFAULT);
        if (dset < 0) {
            throw std::runtime_error("read_partition: missing /field/cell/coords in " + path);
        }
        H5FileGuard dset_guard(dset);
        hid_t dspace = H5Dget_space(dset);
        if (dspace < 0) {
            throw std::runtime_error("read_partition: H5Dget_space failed for /field/cell/coords");
        }
        H5FileGuard space_guard(dspace);
        int ndims = H5Sget_simple_extent_ndims(dspace);
        if (ndims < 0 || ndims > 8) {
            throw std::runtime_error("read_partition: invalid coords rank in " + path);
        }
        hsize_t dims[8];
        H5Sget_simple_extent_dims(dspace, dims, nullptr);
        if (ndims >= 4) {
            data.ngll = static_cast<int>(dims[1]);  // NGLL = shape[1]
        } else {
            data.ngll = 5;  // default N+1=5
        }
    }

    // --- Read geometry and material fields ---
    // All stored under /field/cell/ with shape [n_local_cell, NGLL, NGLL, NGLL, ...]
    data.coords = try_read_dataset<gf::Real>(fid, "/field/cell/coords");
    data.jacobian = try_read_dataset<gf::Real>(fid, "/field/cell/jacobian");
    data.dxi_dx = try_read_dataset<gf::Real>(fid, "/field/cell/dxi_dx");
    data.mass = try_read_dataset<gf::Real>(fid, "/field/cell/mass");
    data.vp = try_read_dataset<gf::Real>(fid, "/field/cell/vp");
    data.vs = try_read_dataset<gf::Real>(fid, "/field/cell/vs");
    data.density = try_read_dataset<gf::Real>(fid, "/field/cell/density");
    data.lambda_ = try_read_dataset<gf::Real>(fid, "/field/cell/lambda");
    data.mu_ = try_read_dataset<gf::Real>(fid, "/field/cell/mu");
    data.pml_damping = try_read_dataset<gf::Real>(fid, "/field/cell/damping");
    data.is_pml = try_read_dataset<int8_t>(fid, "/field/cell/is_pml");

    // --- Read C-PML data (optional, falls back to legacy damping if absent) ---
    data.pml_region = try_read_dataset<int32_t>(fid, "/field/cell/pml_region");
    if (data.is_pml.empty() && data.n_local_cell > 0) {
        data.is_pml.assign(static_cast<size_t>(data.n_local_cell), 0);
        if (static_cast<int>(data.pml_region.size()) == data.n_local_cell) {
            for (int e = 0; e < data.n_local_cell; ++e)
                data.is_pml[e] = data.pml_region[e] != 0 ? 1 : 0;
        }
    }
    data.pml_coef_alpha = try_read_dataset<gf::Real>(fid, "/field/cell/pml_coef_alpha");
    data.pml_coef_beta = try_read_dataset<gf::Real>(fid, "/field/cell/pml_coef_beta");
    data.pml_coef_abar = try_read_dataset<gf::Real>(fid, "/field/cell/pml_coef_abar");
    data.pml_coef_strain = try_read_dataset<gf::Real>(fid, "/field/cell/pml_coef_strain");
    const bool has_any_cpml = !data.pml_region.empty() || !data.pml_coef_alpha.empty() ||
                              !data.pml_coef_beta.empty() || !data.pml_coef_abar.empty() ||
                              !data.pml_coef_strain.empty();
    data.has_cpml = !data.pml_region.empty() && !data.pml_coef_alpha.empty() &&
                    !data.pml_coef_beta.empty() && !data.pml_coef_abar.empty() &&
                    !data.pml_coef_strain.empty();
    if (has_any_cpml && !data.has_cpml) {
        throw std::runtime_error(
            "Incomplete C-PML fields: pml_region, pml_coef_alpha, pml_coef_beta, "
            "pml_coef_abar, and pml_coef_strain are all required");
    }

    // --- Read SLS attenuation data (optional) ---
    data.tau_sigma = try_read_dataset<gf::Real>(fid, "/field/cell/tau_sigma");
    data.tau_epsilon_mu = try_read_dataset<gf::Real>(fid, "/field/cell/tau_epsilon_mu");
    data.tau_epsilon_kappa = try_read_dataset<gf::Real>(fid, "/field/cell/tau_epsilon_kappa");
    const bool has_any_attenuation =
        !data.tau_sigma.empty() || !data.tau_epsilon_mu.empty() || !data.tau_epsilon_kappa.empty();
    data.has_attenuation =
        !data.tau_sigma.empty() && !data.tau_epsilon_mu.empty() && !data.tau_epsilon_kappa.empty();
    if (has_any_attenuation && !data.has_attenuation) {
        throw std::runtime_error(
            "Incomplete SLS fields: tau_sigma, tau_epsilon_mu, and "
            "tau_epsilon_kappa are all required; regenerate the partition files");
    }
    if (data.has_attenuation && (data.tau_sigma.size() != data.tau_epsilon_mu.size() ||
                                 data.tau_sigma.size() != data.tau_epsilon_kappa.size())) {
        throw std::runtime_error("SLS relaxation-time fields have inconsistent sizes");
    }

    // --- Read local_cell2rank_node and n_rank_node (CG-SEM rank-level node mapping) ---
    data.local_cell2rank_node = try_read_dataset<int32_t>(fid, "/field/cell/local_cell2rank_node");
    data.local_cell2global_node =
        try_read_dataset<int32_t>(fid, "/field/cell/local_cell2global_node");
    {
        hid_t felem = H5Gopen2(fid, "/field/cell", H5P_DEFAULT);
        if (felem >= 0) {
            read_attr_int(felem, "n_rank_node", data.n_rank_node);
            H5Gclose(felem);
        }
    }

    // --- Read exchange patterns ---
    hid_t exch_grp = H5Gopen2(fid, "/partition/exchange", H5P_DEFAULT);
    if (exch_grp >= 0) {
        H5FileGuard exch_guard(exch_grp);

        hsize_t num_neighbors = 0;
        H5G_info_t grp_info;
        herr_t info_status = H5Gget_info(exch_grp, &grp_info);
        if (info_status >= 0) {
            num_neighbors = grp_info.nlinks;
        }

        for (hsize_t i = 0; i < num_neighbors; ++i) {
            char link_name[256];
            ssize_t name_len = H5Lget_name_by_idx(exch_grp, ".", H5_INDEX_NAME, H5_ITER_NATIVE, i,
                                                  link_name, sizeof(link_name), H5P_DEFAULT);

            if (name_len <= 0)
                continue;

            std::string neighbor_name(link_name, name_len);
            // neighbor_name is like "neighbor_1"
            // Extract rank number after underscore
            size_t underscore = neighbor_name.find('_');
            if (underscore == std::string::npos)
                continue;

            std::string rank_str = neighbor_name.substr(underscore + 1);
            int neighbor_rank = std::stoi(rank_str);

            hid_t ng = H5Gopen2(exch_grp, neighbor_name.c_str(), H5P_DEFAULT);
            if (ng < 0)
                continue;
            H5FileGuard ng_guard(ng);

            auto send_dof = try_read_dataset<int32_t>(ng, "send_dof");
            auto recv_dof = try_read_dataset<int32_t>(ng, "recv_dof");

            if (!send_dof.empty() || !recv_dof.empty()) {
                RankData::ExchangePattern pat;
                pat.neighbor_rank = neighbor_rank;
                pat.send_dof_indices.assign(send_dof.begin(), send_dof.end());
                pat.recv_dof_indices.assign(recv_dof.begin(), recv_dof.end());
                data.exchange_patterns.push_back(std::move(pat));
            }
        }
    }

    // --- Read recording map (GLL-node format) ---
    hid_t rec_grp = -1;
    H5E_BEGIN_TRY {
        rec_grp = H5Gopen2(fid, "/recording", H5P_DEFAULT);
    }
    H5E_END_TRY;
    if (rec_grp >= 0) {
        H5FileGuard rec_guard(rec_grp);
        data.recording.has_recording = true;
        data.recording.gll_node_ids = read_dataset_int64(fid, "/recording/gll_node_ids");
        data.recording.gll_node_coords = read_dataset_double(fid, "/recording/gll_node_coords");
        data.recording.rec_cell_local = read_dataset_int32(fid, "/recording/rec_cell_local");
        data.recording.cell_gll_node_index =
            read_dataset_int32(fid, "/recording/cell_gll_node_index");
        data.recording.rec_cell_global = read_dataset_int64(fid, "/recording/rec_cell_global_ids");
    }

    return data;
}

/// Read partition all from HDF5.
RankData read_partition_all(const std::string& partition_dir) {
    // Count partitions by scanning partition_{r}.h5 files
    int n_partitions = 0;
    for (int r = 0;; ++r) {
        std::string path = partition_dir + "/partition_" + std::to_string(r) + ".h5";
        std::error_code ec;
        if (!std::filesystem::exists(path, ec))
            break;
        ++n_partitions;
    }

    if (n_partitions == 0) {
        throw std::runtime_error("read_partition_all: no partition files found in " +
                                 partition_dir);
    }

    // Helper: append src to dest
    auto concat_vec = [](auto& dest, const auto& src) {
        dest.insert(dest.end(), src.begin(), src.end());
    };

    RankData merged;
    int cumulative_elements = 0;

    // Global GLL node ID -> merged index map (for cross-rank recording dedup)
    std::unordered_map<int64_t, int32_t> global_node_id_to_index;

    for (int r = 0; r < n_partitions; ++r) {
        std::string path = partition_dir + "/partition_" + std::to_string(r) + ".h5";
        RankData part = read_partition(path, r);

        // Verify NGLL consistency
        if (r > 0 && part.ngll != merged.ngll) {
            throw std::runtime_error("read_partition_all: partition " + std::to_string(r) +
                                     " has NGLL=" + std::to_string(part.ngll) + " but expected " +
                                     std::to_string(merged.ngll));
        }

        // Use local_cell2global_node for merged ibool — global IDs are already
        // consistent across ranks (shared nodes have same global ID), so no offset
        // is needed.  This correctly couples elements across original rank
        // boundaries for single-GPU CG-SEM.
        if (r == 0) {
            // Save global ibool before move (part is consumed by std::move below)
            auto global_ibool = std::move(part.local_cell2global_node);
            merged = std::move(part);
            merged.exchange_patterns.clear();
            merged.ghost_cell_ids.clear();
            merged.ghost_owners.clear();
            merged.local_cell2rank_node = std::move(global_ibool);
            cumulative_elements = merged.n_local_cell;
            // Register rank-0 recording nodes in global map
            if (merged.recording.has_recording) {
                for (size_t i = 0; i < merged.recording.gll_node_ids.size(); ++i) {
                    global_node_id_to_index[merged.recording.gll_node_ids[i]] =
                        static_cast<int32_t>(i);
                }
            }
        } else {
            // Concatenate element-based arrays
            concat_vec(merged.local_cell_ids, part.local_cell_ids);
            concat_vec(merged.coords, part.coords);
            concat_vec(merged.jacobian, part.jacobian);
            concat_vec(merged.dxi_dx, part.dxi_dx);
            concat_vec(merged.mass, part.mass);
            concat_vec(merged.vp, part.vp);
            concat_vec(merged.vs, part.vs);
            concat_vec(merged.density, part.density);
            concat_vec(merged.lambda_, part.lambda_);
            concat_vec(merged.mu_, part.mu_);
            concat_vec(merged.pml_damping, part.pml_damping);
            concat_vec(merged.is_pml, part.is_pml);
            concat_vec(merged.pml_region, part.pml_region);
            concat_vec(merged.pml_coef_alpha, part.pml_coef_alpha);
            concat_vec(merged.pml_coef_beta, part.pml_coef_beta);
            concat_vec(merged.pml_coef_abar, part.pml_coef_abar);
            concat_vec(merged.pml_coef_strain, part.pml_coef_strain);
            merged.has_cpml = merged.has_cpml || part.has_cpml;
            concat_vec(merged.tau_sigma, part.tau_sigma);
            concat_vec(merged.tau_epsilon_mu, part.tau_epsilon_mu);
            concat_vec(merged.tau_epsilon_kappa, part.tau_epsilon_kappa);
            merged.has_attenuation = merged.has_attenuation || part.has_attenuation;

            // Merge ibool using global node IDs (already unique across ranks)
            concat_vec(merged.local_cell2rank_node, part.local_cell2global_node);

            // Merge recording: dedup GLL nodes, offset rec_cell_local, remap index
            if (part.recording.has_recording) {
                merged.recording.has_recording = true;
                // Map this rank's local node index -> merged global node index
                std::vector<int32_t> local_to_merged(part.recording.gll_node_ids.size());
                for (size_t i = 0; i < part.recording.gll_node_ids.size(); ++i) {
                    int64_t gid = part.recording.gll_node_ids[i];
                    auto it = global_node_id_to_index.find(gid);
                    if (it == global_node_id_to_index.end()) {
                        int32_t merged_idx =
                            static_cast<int32_t>(merged.recording.gll_node_ids.size());
                        global_node_id_to_index[gid] = merged_idx;
                        merged.recording.gll_node_ids.push_back(gid);
                        for (int d = 0; d < 3; ++d) {
                            merged.recording.gll_node_coords.push_back(
                                part.recording.gll_node_coords[i * 3 + d]);
                        }
                        local_to_merged[i] = merged_idx;
                    } else {
                        local_to_merged[i] = it->second;
                    }
                }
                // rec_cell_local: offset by cumulative element count
                // rec_cell_global: direct concatenation (already global cell indices)
                concat_vec(merged.recording.rec_cell_global, part.recording.rec_cell_global);
                for (int32_t local_idx : part.recording.rec_cell_local) {
                    merged.recording.rec_cell_local.push_back(local_idx + cumulative_elements);
                }
                // cell_gll_node_index: remap to merged indices
                for (int32_t local_idx : part.recording.cell_gll_node_index) {
                    merged.recording.cell_gll_node_index.push_back(local_to_merged[local_idx]);
                }
            }

            cumulative_elements += part.n_local_cell;
        }
    }

    merged.n_local_cell = cumulative_elements;
    merged.n_ghost_cell = 0;
    merged.n_total_cell = merged.n_local_cell;
    merged.source_partition_start = 0;
    merged.source_partition_count = n_partitions;

    // n_rank_node = max global node ID + 1 (global IDs are 0..n_global_node-1)
    if (!merged.local_cell2rank_node.empty()) {
        int max_id = *std::max_element(merged.local_cell2rank_node.begin(),
                                       merged.local_cell2rank_node.end());
        merged.n_rank_node = max_id + 1;
    } else {
        merged.n_rank_node = 0;
    }

    return merged;
}

RankData read_partition_range(const std::string& partition_dir, int effective_rank,
                              int n_effective) {
    // Count total partitions
    int n_partitions = 0;
    for (int r = 0;; ++r) {
        std::string path = partition_dir + "/partition_" + std::to_string(r) + ".h5";
        std::error_code ec;
        if (!std::filesystem::exists(path, ec))
            break;
        ++n_partitions;
    }

    if (n_partitions == 0) {
        throw std::runtime_error("read_partition_range: no partition files found in " +
                                 partition_dir);
    }
    if (effective_rank >= n_effective) {
        throw std::runtime_error(
            "read_partition_range: effective_rank=" + std::to_string(effective_rank) +
            " >= n_effective=" + std::to_string(n_effective));
    }
    if (n_effective > 1 && n_effective != n_partitions) {
        throw std::runtime_error(
            "Multi-rank partition reduction (1 < effective_nprocs < n_partitions) is "
            "unsupported: run with n_ranks equal to partition count or on 1 GPU");
    }

    // Block distribution
    int base = n_partitions / n_effective;
    int remainder = n_partitions % n_effective;
    int start = effective_rank * base + std::min(effective_rank, remainder);
    int count = base + (effective_rank < remainder ? 1 : 0);

    auto concat_vec = [](auto& dest, const auto& src) {
        dest.insert(dest.end(), src.begin(), src.end());
    };

    RankData merged;
    int cumulative_elements = 0;

    // Global GLL node ID -> merged index map (for cross-partition recording dedup)
    std::unordered_map<int64_t, int32_t> global_node_id_to_index;

    for (int i = 0; i < count; ++i) {
        int part_rank = start + i;
        std::string path = partition_dir + "/partition_" + std::to_string(part_rank) + ".h5";
        RankData part = read_partition(path, part_rank);

        if (i > 0 && part.ngll != merged.ngll) {
            throw std::runtime_error(
                "read_partition_range: partition " + std::to_string(part_rank) +
                " NGLL=" + std::to_string(part.ngll) + " expected " + std::to_string(merged.ngll));
        }

        if (i == 0) {
            merged = std::move(part);
            merged.exchange_patterns.clear();
            merged.ghost_cell_ids.clear();
            merged.ghost_owners.clear();
            cumulative_elements = merged.n_local_cell;
            // Register first partition's recording nodes in global map
            if (merged.recording.has_recording) {
                for (size_t i = 0; i < merged.recording.gll_node_ids.size(); ++i) {
                    global_node_id_to_index[merged.recording.gll_node_ids[i]] =
                        static_cast<int32_t>(i);
                }
            }
        } else {
            concat_vec(merged.local_cell_ids, part.local_cell_ids);
            concat_vec(merged.coords, part.coords);
            concat_vec(merged.jacobian, part.jacobian);
            concat_vec(merged.dxi_dx, part.dxi_dx);
            concat_vec(merged.mass, part.mass);
            concat_vec(merged.vp, part.vp);
            concat_vec(merged.vs, part.vs);
            concat_vec(merged.density, part.density);
            concat_vec(merged.lambda_, part.lambda_);
            concat_vec(merged.mu_, part.mu_);
            concat_vec(merged.pml_damping, part.pml_damping);
            concat_vec(merged.is_pml, part.is_pml);
            concat_vec(merged.pml_region, part.pml_region);
            concat_vec(merged.pml_coef_alpha, part.pml_coef_alpha);
            concat_vec(merged.pml_coef_beta, part.pml_coef_beta);
            concat_vec(merged.pml_coef_abar, part.pml_coef_abar);
            concat_vec(merged.pml_coef_strain, part.pml_coef_strain);
            merged.has_cpml = merged.has_cpml || part.has_cpml;
            concat_vec(merged.tau_sigma, part.tau_sigma);
            concat_vec(merged.tau_epsilon_mu, part.tau_epsilon_mu);
            concat_vec(merged.tau_epsilon_kappa, part.tau_epsilon_kappa);
            merged.has_attenuation = merged.has_attenuation || part.has_attenuation;

            if (part.recording.has_recording) {
                merged.recording.has_recording = true;
                std::vector<int32_t> local_to_merged(part.recording.gll_node_ids.size());
                for (size_t i = 0; i < part.recording.gll_node_ids.size(); ++i) {
                    int64_t gid = part.recording.gll_node_ids[i];
                    auto it = global_node_id_to_index.find(gid);
                    if (it == global_node_id_to_index.end()) {
                        int32_t merged_idx =
                            static_cast<int32_t>(merged.recording.gll_node_ids.size());
                        global_node_id_to_index[gid] = merged_idx;
                        merged.recording.gll_node_ids.push_back(gid);
                        for (int d = 0; d < 3; ++d) {
                            merged.recording.gll_node_coords.push_back(
                                part.recording.gll_node_coords[i * 3 + d]);
                        }
                        local_to_merged[i] = merged_idx;
                    } else {
                        local_to_merged[i] = it->second;
                    }
                }
                for (int32_t local_idx : part.recording.rec_cell_local) {
                    merged.recording.rec_cell_local.push_back(local_idx + cumulative_elements);
                }
                // rec_cell_global: direct concatenation (already global cell indices)
                concat_vec(merged.recording.rec_cell_global, part.recording.rec_cell_global);
                for (int32_t local_idx : part.recording.cell_gll_node_index) {
                    merged.recording.cell_gll_node_index.push_back(local_to_merged[local_idx]);
                }
            }

            cumulative_elements += part.n_local_cell;
        }
    }

    merged.n_local_cell = cumulative_elements;
    merged.n_ghost_cell = 0;
    merged.n_total_cell = merged.n_local_cell;
    merged.source_partition_start = start;
    merged.source_partition_count = count;

    // Clear per-rank ibool — cannot merge across partitions
    merged.local_cell2rank_node.clear();
    merged.n_rank_node = 0;

    return merged;
}
/// Read config from HDF5.
ConfigData read_config(const std::string& path) {
    hid_t fid = open_read(path);
    H5FileGuard guard(fid);

    ConfigData cfg;
    cfg.title = "untitled";

    // New config.h5 schema: values are attributes under /simulation.
    hid_t sim_grp = H5Gopen2(fid, "/simulation", H5P_DEFAULT);
    if (sim_grp >= 0) {
        H5FileGuard sim_guard(sim_grp);

        read_attr_string(sim_grp, "title", cfg.title);

        if (read_attr_int(sim_grp, "periodic_mode", cfg.periodic_mode)) {
            if (!cfg.periodic_mode ||
                !read_attr_double(sim_grp, "periodic_length_m", cfg.periodic_length_m) ||
                !read_attr_double(sim_grp, "periodic_amplitude_m", cfg.periodic_amplitude_m) ||
                !read_attr_int(sim_grp, "periodic_component", cfg.periodic_component) ||
                !read_attr_int(sim_grp, "periodic_ranks", cfg.periodic_ranks) ||
                !(cfg.periodic_length_m > 0 && cfg.periodic_amplitude_m > 0) ||
                cfg.periodic_component < 0 || cfg.periodic_component > 2) {
                throw std::runtime_error("Invalid periodic wave parameters");
            }
        }
        int poly_order = 0;
        if (read_attr_int(sim_grp, "polynomial_order", poly_order) && poly_order > 0) {
            cfg.polynomial_order = poly_order;
        } else {
            cfg.polynomial_order = 3;
        }

        if (!read_attr_double(sim_grp, "solver_dt", cfg.solver_dt)) {
            throw std::runtime_error("Missing required /simulation attribute: solver_dt");
        }
        if (!read_attr_double(sim_grp, "output_dt_s", cfg.output_dt_s)) {
            cfg.output_dt_s = cfg.solver_dt;
        }
        if (!read_attr_int(sim_grp, "snapshot_stride", cfg.snapshot_stride)) {
            cfg.snapshot_stride = 1;
        }
        if (!read_attr_int(sim_grp, "nsteps", cfg.nsteps)) {
            throw std::runtime_error("Missing required /simulation attribute: nsteps");
        }
        read_attr_double(sim_grp, "cfl_safety", cfg.cfl_safety);
        read_attr_string(sim_grp, "snapshot_precision", cfg.snapshot_precision);
        read_attr_double(sim_grp, "record_depth_max_m", cfg.record_depth_max_m);
        read_attr_double(sim_grp, "record_depth_actual_m", cfg.record_depth_actual_m);
        read_attr_int(sim_grp, "nx_elements", cfg.nx_elements);
        read_attr_int(sim_grp, "ny_elements", cfg.ny_elements);
        read_attr_int(sim_grp, "nz_elements", cfg.nz_elements);
        read_attr_int(sim_grp, "pml_xmin", cfg.pml_xmin);
        read_attr_int(sim_grp, "pml_xmax", cfg.pml_xmax);
        read_attr_int(sim_grp, "pml_ymin", cfg.pml_ymin);
        read_attr_int(sim_grp, "pml_ymax", cfg.pml_ymax);
        read_attr_int(sim_grp, "pml_zmin", cfg.pml_zmin);
        read_attr_int(sim_grp, "pml_zmax", cfg.pml_zmax);
        cfg.tilex_elements = read_dataset_int(sim_grp, "tilex_elements");
        cfg.tiley_elements = read_dataset_int(sim_grp, "tiley_elements");
        read_attr_double(sim_grp, "restart_dt_s", cfg.restart_dt_s);
        read_attr_int(sim_grp, "restart_stride", cfg.restart_stride);
        read_attr_int(sim_grp, "log_stride", cfg.log_stride);
    } else {
        // Legacy flat-dataset fallback for old C++ tests/files.
        auto poly_order = try_read_dataset<double>(fid, "polynomial_order");
        cfg.polynomial_order = poly_order.empty() ? 3 : static_cast<int>(poly_order[0]);

        auto dt = try_read_dataset<double>(fid, "dt");
        cfg.solver_dt = dt.empty() ? 0.005 : dt[0];
        cfg.output_dt_s = cfg.solver_dt;

        auto nsteps = try_read_dataset<double>(fid, "nsteps");
        cfg.nsteps = nsteps.empty() ? 1000 : static_cast<int>(nsteps[0]);

        auto cfl = try_read_dataset<double>(fid, "cfl_safety");
        cfg.cfl_safety = cfl.empty() ? 1.0 : cfl[0];

        cfg.snapshot_stride = 1;
        cfg.snapshot_precision = "float32";
        auto use_f32 = try_read_dataset<int64_t>(fid, "use_float32");
        if (!use_f32.empty())
            cfg.snapshot_precision = (use_f32[0] == 1) ? "float32" : "float64";
    }

    // Domain bounds: new schema stores attributes under /domain; keep legacy fallback.
    hid_t domain_grp = H5Gopen2(fid, "/domain", H5P_DEFAULT);
    if (domain_grp >= 0) {
        H5FileGuard domain_guard(domain_grp);
        read_attr_double(domain_grp, "xmin", cfg.xmin);
        read_attr_double(domain_grp, "xmax", cfg.xmax);
        read_attr_double(domain_grp, "ymin", cfg.ymin);
        read_attr_double(domain_grp, "ymax", cfg.ymax);
        read_attr_double(domain_grp, "zmin", cfg.zmin);
        read_attr_double(domain_grp, "zmax", cfg.zmax);
    } else {
        auto xmin = try_read_dataset<double>(fid, "xmin");
        auto xmax = try_read_dataset<double>(fid, "xmax");
        auto ymin = try_read_dataset<double>(fid, "ymin");
        auto ymax = try_read_dataset<double>(fid, "ymax");
        auto zmin = try_read_dataset<double>(fid, "zmin");
        auto zmax = try_read_dataset<double>(fid, "zmax");
        if (!xmin.empty())
            cfg.xmin = xmin[0];
        if (!xmax.empty())
            cfg.xmax = xmax[0];
        if (!ymin.empty())
            cfg.ymin = ymin[0];
        if (!ymax.empty())
            cfg.ymax = ymax[0];
        if (!zmin.empty())
            cfg.zmin = zmin[0];
        if (!zmax.empty())
            cfg.zmax = zmax[0];
    }

    auto read_wavefield_output = [&](bool is_periodic) {
        hid_t wf_grp = -1;
        H5E_BEGIN_TRY {
            wf_grp = H5Gopen2(fid, "/output/wavefield", H5P_DEFAULT);
        }
        H5E_END_TRY;
        if (wf_grp >= 0) {
            H5FileGuard wf_guard(wf_grp);
            int enabled_flag = 0;
            read_attr_int(wf_grp, "enabled", enabled_flag);
            cfg.wavefield_output.enabled = (enabled_flag != 0);
            read_attr_double(wf_grp, "dt_s", cfg.wavefield_output.dt_s);
            read_attr_int(wf_grp, "stride", cfg.wavefield_output.stride);
            read_attr_string(wf_grp, "precision", cfg.wavefield_output.precision);
            int include_pml_flag = 0;
            read_attr_int(wf_grp, "include_pml", include_pml_flag);
            cfg.wavefield_output.include_pml = (include_pml_flag != 0);
            std::string fields_csv;
            read_attr_string(wf_grp, "fields", fields_csv);
            cfg.wavefield_output.fields = parse_output_fields(fields_csv);
            if (cfg.wavefield_output.enabled && !cfg.wavefield_output.fields.any()) {
                throw std::runtime_error(
                    "/output/wavefield is enabled but specifies no output fields");
            }
            if (cfg.wavefield_output.precision != "float32" &&
                cfg.wavefield_output.precision != "float64") {
                throw std::runtime_error("Invalid /output/wavefield precision: " +
                                         cfg.wavefield_output.precision);
            }
            if (cfg.wavefield_output.enabled && cfg.wavefield_output.stride > 0) {
                cfg.snapshot_stride = cfg.wavefield_output.stride;
                cfg.snapshot_precision = cfg.wavefield_output.precision;
            }
        } else {
            // Backward-compatible default when /output/wavefield is absent.
            cfg.wavefield_output.enabled = (cfg.snapshot_stride > 0);
            cfg.wavefield_output.dt_s = cfg.output_dt_s;
            cfg.wavefield_output.stride = cfg.snapshot_stride;
            cfg.wavefield_output.precision =
                cfg.snapshot_precision.empty() ? "float32" : cfg.snapshot_precision;
            cfg.wavefield_output.include_pml = is_periodic;
            if (is_periodic) {
                cfg.wavefield_output.fields = {true, true, true, false};
            } else {
                cfg.wavefield_output.fields = {false, false, false, true};
            }
        }
    };

    auto read_station_output = [&]() {
        hid_t st_grp = -1;
        H5E_BEGIN_TRY {
            st_grp = H5Gopen2(fid, "/output/stations", H5P_DEFAULT);
        }
        H5E_END_TRY;
        if (st_grp < 0)
            return;
        H5FileGuard st_guard(st_grp);
        int enabled_flag = 0;
        read_attr_int(st_grp, "enabled", enabled_flag);
        cfg.station_output.enabled = (enabled_flag != 0);
        read_attr_double(st_grp, "dt_s", cfg.station_output.dt_s);
        read_attr_int(st_grp, "stride", cfg.station_output.stride);
        read_attr_string(st_grp, "precision", cfg.station_output.precision);
        std::string fields_csv;
        read_attr_string(st_grp, "fields", fields_csv);
        cfg.station_output.fields = parse_output_fields(fields_csv);
        read_attr_int(st_grp, "n_stations", cfg.station_output.n_stations);
        read_attr_int(st_grp, "n_strain_entries", cfg.station_output.n_strain_entries);
        if (!cfg.station_output.enabled)
            return;
        if (!cfg.station_output.fields.any())
            throw std::runtime_error("/output/stations is enabled but specifies no output fields");
        if (cfg.station_output.stride < 1)
            throw std::runtime_error("/output/stations is enabled with invalid stride");
        if (cfg.station_output.precision != "float32" &&
            cfg.station_output.precision != "float64") {
            throw std::runtime_error("Invalid /output/stations precision: " +
                                     cfg.station_output.precision);
        }
        if (cfg.station_output.n_stations > 0) {
            cfg.station_output.names = read_string_dataset(st_grp, "names");
            cfg.station_output.coords = read_dataset_impl<double>(st_grp, "coords");
            cfg.station_output.canonical_cell_ids =
                read_dataset_impl<int64_t>(st_grp, "canonical_cell_ids");
            cfg.station_output.canonical_weights =
                read_dataset_impl<gf::Real>(st_grp, "canonical_weights");
        }
        if (cfg.station_output.n_strain_entries > 0) {
            cfg.station_output.strain_station_index =
                read_dataset_impl<int32_t>(st_grp, "strain_station_index");
            cfg.station_output.strain_cell_ids =
                read_dataset_impl<int64_t>(st_grp, "strain_cell_ids");
            cfg.station_output.strain_grad_weights =
                read_dataset_impl<gf::Real>(st_grp, "strain_grad_weights");
            cfg.station_output.strain_cell_centroids =
                read_dataset_impl<double>(st_grp, "strain_cell_centroids");
            cfg.station_output.strain_vp_m_s = read_dataset_impl<double>(st_grp, "strain_vp_m_s");
            cfg.station_output.strain_vs_m_s = read_dataset_impl<double>(st_grp, "strain_vs_m_s");
            cfg.station_output.strain_density_kg_m3 =
                read_dataset_impl<double>(st_grp, "strain_density_kg_m3");
        }
    };

    if (cfg.periodic_mode) {
        if (H5Lexists(fid, "/source", H5P_DEFAULT) > 0 || !(cfg.solver_dt > 0) ||
            cfg.snapshot_stride < 1 || cfg.nsteps < 2)
            throw std::runtime_error("Periodic waves require valid timing and no source");
        read_wavefield_output(true);
        read_station_output();
        return cfg;
    }

    // Source data: new schema stores datasets/attrs under /source; keep legacy fallback.
    hid_t source_grp = H5Gopen2(fid, "/source", H5P_DEFAULT);
    if (source_grp >= 0) {
        H5FileGuard source_guard(source_grp);
        cfg.stf_t = try_read_dataset<gf::Real>(fid, "/source/stf_t");
        cfg.stf_values = try_read_dataset<gf::Real>(fid, "/source/stf_values");
        read_attr_double(source_grp, "x", cfg.source_x);
        read_attr_double(source_grp, "y", cfg.source_y);
        read_attr_double(source_grp, "z", cfg.source_z);
        auto force_vec = try_read_dataset<double>(fid, "/source/force_vector");
        if (!force_vec.empty()) {
            if (force_vec.size() != 3)
                throw std::runtime_error("/source/force_vector must have exactly 3 components");
            const double norm =
                std::sqrt(force_vec[0] * force_vec[0] + force_vec[1] * force_vec[1] +
                          force_vec[2] * force_vec[2]);
            if (!std::isfinite(force_vec[0]) || !std::isfinite(force_vec[1]) ||
                !std::isfinite(force_vec[2]) || !(norm > 0.0)) {
                throw std::runtime_error("/source/force_vector must be finite and non-zero");
            }
            cfg.source_force_vector = {static_cast<gf::Real>(force_vec[0]),
                                       static_cast<gf::Real>(force_vec[1]),
                                       static_cast<gf::Real>(force_vec[2])};
        }
    } else {
        cfg.stf_t = try_read_dataset<gf::Real>(fid, "stf_t");
        cfg.stf_values = try_read_dataset<gf::Real>(fid, "stf_values");
        auto src_x = try_read_dataset<double>(fid, "source_x");
        auto src_y = try_read_dataset<double>(fid, "source_y");
        auto src_z = try_read_dataset<double>(fid, "source_z");
        if (!src_x.empty())
            cfg.source_x = src_x[0];
        if (!src_y.empty())
            cfg.source_y = src_y[0];
        if (!src_z.empty())
            cfg.source_z = src_z[0];
    }

    // Source element location data (precomputed by source_locator.py)
    cfg.src_cell_ids = try_read_dataset<int64_t>(fid, "/source/cells/cell_ids");
    cfg.src_weights = try_read_dataset<gf::Real>(fid, "/source/cells/weights");
    cfg.n_src_cell = static_cast<int>(cfg.src_cell_ids.size());

    read_wavefield_output(false);
    read_station_output();
    return cfg;
}

}  // namespace gf
