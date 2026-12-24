// forward/share/src/station.cpp
#include "sem/station.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sem {

namespace {

struct H5Guard {
    hid_t id;
    explicit H5Guard(hid_t handle) : id(handle) {}
    ~H5Guard() {
        if (id < 0)
            return;
        const H5I_type_t kind = H5Iget_type(id);
        if (kind == H5I_FILE)
            H5Fclose(id);
        else if (kind == H5I_GROUP)
            H5Gclose(id);
        else if (kind == H5I_DATASET)
            H5Dclose(id);
        else if (kind == H5I_DATASPACE)
            H5Sclose(id);
        else if (kind == H5I_ATTR)
            H5Aclose(id);
        else if (kind == H5I_DATATYPE)
            H5Tclose(id);
    }
};

void write_scalar_attr(hid_t loc_id, const std::string& name, hid_t type_id, const void* value) {
    hid_t space = H5Screate(H5S_SCALAR);
    if (space < 0)
        throw std::runtime_error("H5Screate failed for attr: " + name);
    H5Guard space_guard(space);
    hid_t attr = H5Acreate2(loc_id, name.c_str(), type_id, space, H5P_DEFAULT, H5P_DEFAULT);
    if (attr < 0)
        throw std::runtime_error("H5Acreate2 failed for attr: " + name);
    H5Guard attr_guard(attr);
    if (H5Awrite(attr, type_id, value) < 0)
        throw std::runtime_error("H5Awrite failed for attr: " + name);
}

void write_string_attr(hid_t loc_id, const std::string& name, const std::string& value) {
    hid_t str_type = H5Tcopy(H5T_C_S1);
    H5Guard type_guard(str_type);
    H5Tset_size(str_type, value.empty() ? 1 : value.size());
    if (value.empty())
        H5Tset_strpad(str_type, H5T_STR_NULLTERM);
    hid_t space = H5Screate(H5S_SCALAR);
    H5Guard space_guard(space);
    hid_t attr = H5Acreate2(loc_id, name.c_str(), str_type, space, H5P_DEFAULT, H5P_DEFAULT);
    if (attr < 0)
        throw std::runtime_error("H5Acreate2 failed for string attr: " + name);
    H5Guard attr_guard(attr);
    const char empty_byte = '\0';
    if (H5Awrite(attr, str_type, value.empty() ? &empty_byte : value.c_str()) < 0)
        throw std::runtime_error("H5Awrite failed for string attr: " + name);
}

template <typename T>
void write_dataset_nd(hid_t loc_id, const std::string& name, const std::vector<T>& data,
                      hid_t file_type, hid_t mem_type, const std::vector<hsize_t>& dims) {
    hid_t space = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
    if (space < 0)
        throw std::runtime_error("H5Screate_simple failed for " + name);
    H5Guard space_guard(space);
    hid_t dset =
        H5Dcreate2(loc_id, name.c_str(), file_type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0)
        throw std::runtime_error("H5Dcreate2 failed for " + name);
    H5Guard dset_guard(dset);
    hsize_t total = 1;
    for (hsize_t dim : dims)
        total *= dim;
    if (total > 0) {
        if (H5Dwrite(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()) < 0)
            throw std::runtime_error("H5Dwrite failed for " + name);
    }
}

void write_fixed_strings(hid_t loc_id, const std::string& name,
                         const std::vector<std::string>& strings) {
    size_t max_len = 1;
    for (const auto& str : strings)
        max_len = std::max(max_len, str.size());
    std::vector<char> buffer(strings.size() * max_len, '\0');
    for (size_t i = 0; i < strings.size(); ++i)
        std::copy(strings[i].begin(), strings[i].end(), buffer.begin() + i * max_len);

    hid_t type = H5Tcopy(H5T_C_S1);
    H5Guard type_guard(type);
    H5Tset_size(type, max_len);
    H5Tset_strpad(type, H5T_STR_NULLPAD);
    hsize_t dim = static_cast<hsize_t>(strings.size());
    hid_t space = H5Screate_simple(1, &dim, nullptr);
    H5Guard space_guard(space);
    hid_t dset =
        H5Dcreate2(loc_id, name.c_str(), type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Guard dset_guard(dset);
    if (!strings.empty() && H5Dwrite(dset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data()) < 0)
        throw std::runtime_error("H5Dwrite failed for string dataset: " + name);
}

template <typename T>
std::vector<T> read_dataset_flat(hid_t loc_id, const std::string& name, hid_t mem_type,
                                 std::vector<hsize_t>* out_dims = nullptr) {
    hid_t dset = H5Dopen2(loc_id, name.c_str(), H5P_DEFAULT);
    if (dset < 0)
        throw std::runtime_error("H5Dopen2 failed for " + name);
    H5Guard dset_guard(dset);
    hid_t space = H5Dget_space(dset);
    if (space < 0)
        throw std::runtime_error("H5Dget_space failed for " + name);
    H5Guard space_guard(space);
    const int ndims = H5Sget_simple_extent_ndims(space);
    std::vector<hsize_t> dims(ndims);
    H5Sget_simple_extent_dims(space, dims.data(), nullptr);
    hsize_t total = 1;
    for (hsize_t dim : dims)
        total *= dim;
    std::vector<T> values(static_cast<size_t>(total));
    if (total > 0 && H5Dread(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0)
        throw std::runtime_error("H5Dread failed for " + name);
    if (out_dims != nullptr)
        *out_dims = std::move(dims);
    return values;
}

std::string format_fields_csv(const OutputFieldMask& mask) {
    std::string out;
    auto append = [&](const char* name) {
        if (!out.empty())
            out += ",";
        out += name;
    };
    if (mask.displacement)
        append("displacement");
    if (mask.velocity)
        append("velocity");
    if (mask.acceleration)
        append("acceleration");
    if (mask.strain)
        append("strain");
    return out;
}

void interpolate_vector_field(const std::vector<sem::Real>& rank_node_field,
                              const std::vector<int32_t>& local_cell2rank_node, int local_cell,
                              int n_node, const sem::Real* weights, double out_vec[3]) {
    const size_t map_base = static_cast<size_t>(local_cell) * static_cast<size_t>(n_node);
    double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
    for (int n = 0; n < n_node; ++n) {
        const double weight = static_cast<double>(weights[n]);
        const size_t dof = static_cast<size_t>(local_cell2rank_node[map_base + n]) * 3;
        sum0 += weight * static_cast<double>(rank_node_field[dof + 0]);
        sum1 += weight * static_cast<double>(rank_node_field[dof + 1]);
        sum2 += weight * static_cast<double>(rank_node_field[dof + 2]);
    }
    out_vec[0] = sum0;
    out_vec[1] = sum1;
    out_vec[2] = sum2;
}

void evaluate_strain_voigt(const std::vector<sem::Real>& rank_node_displacement,
                           const std::vector<int32_t>& local_cell2rank_node, int local_cell,
                           int n_node, const sem::Real* grad_weights, double out_strain[6]) {
    const size_t map_base = static_cast<size_t>(local_cell) * static_cast<size_t>(n_node);
    const size_t ref_dof = static_cast<size_t>(local_cell2rank_node[map_base]) * 3;
    const double u_ref0 = static_cast<double>(rank_node_displacement[ref_dof + 0]);
    const double u_ref1 = static_cast<double>(rank_node_displacement[ref_dof + 1]);
    const double u_ref2 = static_cast<double>(rank_node_displacement[ref_dof + 2]);

    double du_dx[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (int n = 0; n < n_node; ++n) {
        const size_t dof = static_cast<size_t>(local_cell2rank_node[map_base + n]) * 3;
        // Gradient weights sum to zero; subtract node 0 to prevent FP32 cancellation.
        const double ux = static_cast<double>(rank_node_displacement[dof + 0]) - u_ref0;
        const double uy = static_cast<double>(rank_node_displacement[dof + 1]) - u_ref1;
        const double uz = static_cast<double>(rank_node_displacement[dof + 2]) - u_ref2;
        const double gx = static_cast<double>(grad_weights[n * 3 + 0]);
        const double gy = static_cast<double>(grad_weights[n * 3 + 1]);
        const double gz = static_cast<double>(grad_weights[n * 3 + 2]);
        du_dx[0][0] += ux * gx;
        du_dx[0][1] += ux * gy;
        du_dx[0][2] += ux * gz;
        du_dx[1][0] += uy * gx;
        du_dx[1][1] += uy * gy;
        du_dx[1][2] += uy * gz;
        du_dx[2][0] += uz * gx;
        du_dx[2][1] += uz * gy;
        du_dx[2][2] += uz * gz;
    }
    out_strain[0] = du_dx[0][0];
    out_strain[1] = du_dx[1][1];
    out_strain[2] = du_dx[2][2];
    out_strain[3] = 0.5 * (du_dx[0][1] + du_dx[1][0]);
    out_strain[4] = 0.5 * (du_dx[0][2] + du_dx[2][0]);
    out_strain[5] = 0.5 * (du_dx[1][2] + du_dx[2][1]);
}

}  // namespace

StationRecorder::StationRecorder(const std::string& output_dir, int rank, int effective_nprocs,
                                 int ngll, double solver_dt, const StationOutputSettings& settings,
                                 const std::vector<int64_t>& local_cell_ids)
    : output_dir_(output_dir),
      rank_(rank),
      effective_nprocs_(effective_nprocs),
      ngll_(ngll),
      n_node_(ngll * ngll * ngll),
      solver_dt_(solver_dt),
      settings_(settings),
      use_float32_(settings.precision != "float64") {
    std::unordered_map<int64_t, int32_t> global_to_local;
    global_to_local.reserve(local_cell_ids.size());
    for (size_t i = 0; i < local_cell_ids.size(); ++i)
        global_to_local[local_cell_ids[i]] = static_cast<int32_t>(i);

    for (int station_idx = 0; station_idx < settings_.n_stations; ++station_idx) {
        const auto found = global_to_local.find(settings_.canonical_cell_ids[station_idx]);
        if (found == global_to_local.end())
            continue;
        local_station_indices_.push_back(station_idx);
        local_continuous_cells_.push_back(found->second);
        const size_t offset = static_cast<size_t>(station_idx) * static_cast<size_t>(n_node_);
        local_continuous_weights_.insert(local_continuous_weights_.end(),
                                         settings_.canonical_weights.begin() + offset,
                                         settings_.canonical_weights.begin() + offset + n_node_);
    }

    if (settings_.fields.strain) {
        for (int entry_idx = 0; entry_idx < settings_.n_strain_entries; ++entry_idx) {
            const auto found = global_to_local.find(settings_.strain_cell_ids[entry_idx]);
            if (found == global_to_local.end())
                continue;
            local_strain_entry_indices_.push_back(entry_idx);
            local_strain_cells_.push_back(found->second);
            const size_t stride = static_cast<size_t>(n_node_) * 3;
            const size_t offset = static_cast<size_t>(entry_idx) * stride;
            local_strain_grad_weights_.insert(
                local_strain_grad_weights_.end(), settings_.strain_grad_weights.begin() + offset,
                settings_.strain_grad_weights.begin() + offset + stride);
        }
    }
}

std::string StationRecorder::shard_path(int rank) const {
    return output_dir_ + "/.stations_rank_" + std::to_string(rank) + ".h5";
}

std::string StationRecorder::final_path() const {
    return output_dir_ + "/stations.h5";
}

void StationRecorder::sample_cpu(int step, double time_s, const RankData& part,
                                 const std::vector<sem::Real>& displacement,
                                 const std::vector<sem::Real>& velocity,
                                 const std::vector<sem::Real>& acceleration) {
    steps_.push_back(step);
    times_s_.push_back(time_s);

    const size_t n_local_cont = local_station_indices_.size();
    const size_t n_local_strain = local_strain_entry_indices_.size();
    double vec[3];
    if (settings_.fields.displacement) {
        for (size_t i = 0; i < n_local_cont; ++i) {
            interpolate_vector_field(displacement, part.local_cell2rank_node,
                                     local_continuous_cells_[i], n_node_,
                                     local_continuous_weights_.data() + i * n_node_, vec);
            disp_samples_.insert(disp_samples_.end(), vec, vec + 3);
        }
    }
    if (settings_.fields.velocity) {
        for (size_t i = 0; i < n_local_cont; ++i) {
            interpolate_vector_field(velocity, part.local_cell2rank_node,
                                     local_continuous_cells_[i], n_node_,
                                     local_continuous_weights_.data() + i * n_node_, vec);
            vel_samples_.insert(vel_samples_.end(), vec, vec + 3);
        }
    }
    if (settings_.fields.acceleration) {
        for (size_t i = 0; i < n_local_cont; ++i) {
            interpolate_vector_field(acceleration, part.local_cell2rank_node,
                                     local_continuous_cells_[i], n_node_,
                                     local_continuous_weights_.data() + i * n_node_, vec);
            acc_samples_.insert(acc_samples_.end(), vec, vec + 3);
        }
    }
    if (settings_.fields.strain) {
        double voigt[6];
        for (size_t i = 0; i < n_local_strain; ++i) {
            evaluate_strain_voigt(displacement, part.local_cell2rank_node, local_strain_cells_[i],
                                  n_node_, local_strain_grad_weights_.data() + i * n_node_ * 3,
                                  voigt);
            strain_samples_.insert(strain_samples_.end(), voigt, voigt + 6);
        }
    }
}

void StationRecorder::append_sample(int step, double time_s,
                                    const std::vector<sem::Real>& displacement_sample,
                                    const std::vector<sem::Real>& velocity_sample,
                                    const std::vector<sem::Real>& acceleration_sample,
                                    const std::vector<sem::Real>& strain_sample) {
    steps_.push_back(step);
    times_s_.push_back(time_s);
    if (settings_.fields.displacement) {
        for (sem::Real value : displacement_sample)
            disp_samples_.push_back(static_cast<double>(value));
    }
    if (settings_.fields.velocity) {
        for (sem::Real value : velocity_sample)
            vel_samples_.push_back(static_cast<double>(value));
    }
    if (settings_.fields.acceleration) {
        for (sem::Real value : acceleration_sample)
            acc_samples_.push_back(static_cast<double>(value));
    }
    if (settings_.fields.strain) {
        for (sem::Real value : strain_sample)
            strain_samples_.push_back(static_cast<double>(value));
    }
}

void StationRecorder::flush_shard() const {
    std::filesystem::create_directories(output_dir_);
    const std::string target_path = shard_path(rank_);
    const std::string tmp_path = target_path + ".tmp";

    hid_t file_id = H5Fcreate(tmp_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_id < 0)
        throw std::runtime_error("H5Fcreate failed: " + tmp_path);

    try {
        const hsize_t n_samples = static_cast<hsize_t>(steps_.size());
        const hsize_t n_local_cont = static_cast<hsize_t>(local_station_indices_.size());
        const hsize_t n_local_strain = static_cast<hsize_t>(local_strain_entry_indices_.size());

        write_scalar_attr(file_id, "rank", H5T_NATIVE_INT, &rank_);
        write_dataset_nd(file_id, "steps", steps_, H5T_NATIVE_INT32, H5T_NATIVE_INT32,
                         {n_samples});
        write_dataset_nd(file_id, "time_s", times_s_, H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE,
                         {n_samples});
        write_dataset_nd(file_id, "local_station_indices", local_station_indices_,
                         H5T_NATIVE_INT32, H5T_NATIVE_INT32, {n_local_cont});
        write_dataset_nd(file_id, "local_strain_entry_indices", local_strain_entry_indices_,
                         H5T_NATIVE_INT32, H5T_NATIVE_INT32, {n_local_strain});

        if (settings_.fields.displacement)
            write_dataset_nd(file_id, "displacement", disp_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_cont, 3});
        if (settings_.fields.velocity)
            write_dataset_nd(file_id, "velocity", vel_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_cont, 3});
        if (settings_.fields.acceleration)
            write_dataset_nd(file_id, "acceleration", acc_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_cont, 3});
        if (settings_.fields.strain)
            write_dataset_nd(file_id, "strain", strain_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_strain, 6});

        if (H5Fclose(file_id) < 0)
            throw std::runtime_error("H5Fclose failed: " + tmp_path);
        file_id = -1;
        std::filesystem::rename(tmp_path, target_path);
    } catch (...) {
        if (file_id >= 0)
            H5Fclose(file_id);
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        throw;
    }
}

void StationRecorder::load_for_resume(int restart_step) {
    steps_.clear();
    times_s_.clear();
    disp_samples_.clear();
    vel_samples_.clear();
    acc_samples_.clear();
    strain_samples_.clear();

    const std::string sp = shard_path(rank_);
    const std::string fp = final_path();
    const bool use_shard = std::filesystem::exists(sp);
    const bool use_final = !use_shard && std::filesystem::exists(fp);
    if (!use_shard && !use_final)
        return;

    const std::string path = use_shard ? sp : fp;
    hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0)
        throw std::runtime_error("H5Fopen failed for resume: " + path);
    H5Guard file_guard(file_id);

    auto loaded_steps = read_dataset_flat<int32_t>(file_id, "steps", H5T_NATIVE_INT32);
    auto loaded_times = read_dataset_flat<double>(file_id, "time_s", H5T_NATIVE_DOUBLE);
    size_t keep_count = 0;
    for (size_t i = 0; i < loaded_steps.size(); ++i) {
        if (i > 0 && loaded_steps[i] <= loaded_steps[i - 1])
            throw std::runtime_error("Non-monotonic station steps in " + path);
        if (loaded_steps[i] <= restart_step)
            ++keep_count;
    }

    steps_.assign(loaded_steps.begin(), loaded_steps.begin() + keep_count);
    times_s_.assign(loaded_times.begin(), loaded_times.begin() + keep_count);

    const size_t n_local_cont = local_station_indices_.size();
    const size_t n_local_strain = local_strain_entry_indices_.size();

    auto load_vector_field = [&](const char* name, std::vector<double>& target) {
        if (H5Lexists(file_id, name, H5P_DEFAULT) <= 0)
            return;
        std::vector<hsize_t> dims;
        auto raw = read_dataset_flat<double>(file_id, name, H5T_NATIVE_DOUBLE, &dims);
        if (dims.size() != 3 || dims[2] != 3)
            throw std::runtime_error(std::string("Invalid shape for station field ") + name);
        const size_t cols = static_cast<size_t>(dims[1]);
        target.assign(keep_count * n_local_cont * 3, 0.0);
        if (use_shard) {
            if (cols != n_local_cont)
                throw std::runtime_error(std::string("Station shard column mismatch for ") + name);
            std::copy_n(raw.begin(), keep_count * cols * 3, target.begin());
        } else {
            for (size_t s = 0; s < keep_count; ++s) {
                for (size_t i = 0; i < n_local_cont; ++i) {
                    const size_t gidx = static_cast<size_t>(local_station_indices_[i]);
                    const size_t src = (s * cols + gidx) * 3;
                    const size_t dst = (s * n_local_cont + i) * 3;
                    std::copy_n(raw.begin() + src, 3, target.begin() + dst);
                }
            }
        }
    };

    if (settings_.fields.displacement)
        load_vector_field("displacement", disp_samples_);
    if (settings_.fields.velocity)
        load_vector_field("velocity", vel_samples_);
    if (settings_.fields.acceleration)
        load_vector_field("acceleration", acc_samples_);

    if (settings_.fields.strain && H5Lexists(file_id, "strain", H5P_DEFAULT) > 0) {
        std::vector<hsize_t> dims;
        auto raw = read_dataset_flat<double>(file_id, "strain", H5T_NATIVE_DOUBLE, &dims);
        if (dims.size() != 3 || dims[2] != 6)
            throw std::runtime_error("Invalid shape for station field strain");
        const size_t cols = static_cast<size_t>(dims[1]);
        strain_samples_.assign(keep_count * n_local_strain * 6, 0.0);
        if (use_shard) {
            if (cols != n_local_strain)
                throw std::runtime_error("Station shard column mismatch for strain");
            std::copy_n(raw.begin(), keep_count * cols * 6, strain_samples_.begin());
        } else {
            for (size_t s = 0; s < keep_count; ++s) {
                for (size_t i = 0; i < n_local_strain; ++i) {
                    const size_t gidx = static_cast<size_t>(local_strain_entry_indices_[i]);
                    const size_t src = (s * cols + gidx) * 6;
                    const size_t dst = (s * n_local_strain + i) * 6;
                    std::copy_n(raw.begin() + src, 6, strain_samples_.begin() + dst);
                }
            }
        }
    }
}

void StationRecorder::write_final_file(const std::vector<int32_t>& all_steps,
                                       const std::vector<double>& all_times,
                                       const std::vector<double>& all_disp,
                                       const std::vector<double>& all_vel,
                                       const std::vector<double>& all_acc,
                                       const std::vector<double>& all_strain) const {
    std::filesystem::create_directories(output_dir_);
    const std::string target_path = final_path();
    const std::string tmp_path = target_path + ".tmp";

    hid_t file_id = H5Fcreate(tmp_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_id < 0)
        throw std::runtime_error("H5Fcreate failed: " + tmp_path);

    try {
        const hsize_t n_samples = static_cast<hsize_t>(all_steps.size());
        const hsize_t n_sta = static_cast<hsize_t>(settings_.n_stations);
        const hsize_t n_str = static_cast<hsize_t>(settings_.n_strain_entries);
        const hid_t field_file_type = use_float32_ ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE;

        write_scalar_attr(file_id, "solver_dt", H5T_NATIVE_DOUBLE, &solver_dt_);
        write_scalar_attr(file_id, "station_dt_s", H5T_NATIVE_DOUBLE, &settings_.dt_s);
        write_scalar_attr(file_id, "station_stride", H5T_NATIVE_INT, &settings_.stride);
        write_scalar_attr(file_id, "n_stations", H5T_NATIVE_INT, &settings_.n_stations);
        write_scalar_attr(file_id, "n_strain_entries", H5T_NATIVE_INT,
                          &settings_.n_strain_entries);
        write_string_attr(file_id, "fields", format_fields_csv(settings_.fields));
        write_string_attr(file_id, "precision", use_float32_ ? "float32" : "float64");

        write_fixed_strings(file_id, "names", settings_.names);
        write_dataset_nd(file_id, "coords", settings_.coords, H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE,
                         {n_sta, 3});
        write_dataset_nd(file_id, "steps", all_steps, H5T_NATIVE_INT32, H5T_NATIVE_INT32,
                         {n_samples});
        write_dataset_nd(file_id, "time_s", all_times, H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE,
                         {n_samples});

        if (settings_.fields.displacement)
            write_dataset_nd(file_id, "displacement", all_disp, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_sta, 3});
        if (settings_.fields.velocity)
            write_dataset_nd(file_id, "velocity", all_vel, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_sta, 3});
        if (settings_.fields.acceleration)
            write_dataset_nd(file_id, "acceleration", all_acc, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_sta, 3});
        if (settings_.fields.strain) {
            write_dataset_nd(file_id, "strain", all_strain, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_str, 6});
            write_dataset_nd(file_id, "strain_station_index", settings_.strain_station_index,
                             H5T_NATIVE_INT32, H5T_NATIVE_INT32, {n_str});
            write_dataset_nd(file_id, "strain_cell_id", settings_.strain_cell_ids,
                             H5T_NATIVE_INT64, H5T_NATIVE_INT64, {n_str});
            write_dataset_nd(file_id, "strain_cell_centroid", settings_.strain_cell_centroids,
                             H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE, {n_str, 3});
            write_dataset_nd(file_id, "strain_vp_m_s", settings_.strain_vp_m_s, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_str});
            write_dataset_nd(file_id, "strain_vs_m_s", settings_.strain_vs_m_s, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_str});
            write_dataset_nd(file_id, "strain_density_kg_m3", settings_.strain_density_kg_m3,
                             H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE, {n_str});
        }

        if (H5Fclose(file_id) < 0)
            throw std::runtime_error("H5Fclose failed: " + tmp_path);
        file_id = -1;
        std::filesystem::rename(tmp_path, target_path);
    } catch (...) {
        if (file_id >= 0)
            H5Fclose(file_id);
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        throw;
    }
}

void StationRecorder::write_final_single_rank() const {
    const size_t n_samples = steps_.size();
    const size_t n_sta = static_cast<size_t>(settings_.n_stations);
    const size_t n_str = static_cast<size_t>(settings_.n_strain_entries);
    const size_t n_local_cont = local_station_indices_.size();
    const size_t n_local_strain = local_strain_entry_indices_.size();

    std::vector<double> all_disp, all_vel, all_acc, all_strain;
    auto scatter_vec = [&](const std::vector<double>& src, std::vector<double>& dst) {
        dst.assign(n_samples * n_sta * 3, 0.0);
        for (size_t s = 0; s < n_samples; ++s) {
            for (size_t i = 0; i < n_local_cont; ++i) {
                const size_t gidx = static_cast<size_t>(local_station_indices_[i]);
                std::copy_n(src.begin() + (s * n_local_cont + i) * 3, 3,
                            dst.begin() + (s * n_sta + gidx) * 3);
            }
        }
    };
    if (settings_.fields.displacement)
        scatter_vec(disp_samples_, all_disp);
    if (settings_.fields.velocity)
        scatter_vec(vel_samples_, all_vel);
    if (settings_.fields.acceleration)
        scatter_vec(acc_samples_, all_acc);
    if (settings_.fields.strain) {
        all_strain.assign(n_samples * n_str * 6, 0.0);
        for (size_t s = 0; s < n_samples; ++s) {
            for (size_t i = 0; i < n_local_strain; ++i) {
                const size_t gidx = static_cast<size_t>(local_strain_entry_indices_[i]);
                std::copy_n(strain_samples_.begin() + (s * n_local_strain + i) * 6, 6,
                            all_strain.begin() + (s * n_str + gidx) * 6);
            }
        }
    }

    write_final_file(steps_, times_s_, all_disp, all_vel, all_acc, all_strain);
    std::error_code ec;
    std::filesystem::remove(shard_path(rank_), ec);
}

void StationRecorder::merge_shards_on_rank0() const {
    if (rank_ != 0)
        return;

    std::vector<int32_t> all_steps;
    std::vector<double> all_times;
    std::vector<double> all_disp, all_vel, all_acc, all_strain;
    const size_t n_sta = static_cast<size_t>(settings_.n_stations);
    const size_t n_str = static_cast<size_t>(settings_.n_strain_entries);

    for (int rank = 0; rank < effective_nprocs_; ++rank) {
        const std::string shard_file = shard_path(rank);
        hid_t file_id = H5Fopen(shard_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (file_id < 0)
            throw std::runtime_error("Missing station shard: " + shard_file);
        H5Guard file_guard(file_id);

        auto r_steps = read_dataset_flat<int32_t>(file_id, "steps", H5T_NATIVE_INT32);
        auto r_times = read_dataset_flat<double>(file_id, "time_s", H5T_NATIVE_DOUBLE);
        auto r_cont =
            read_dataset_flat<int32_t>(file_id, "local_station_indices", H5T_NATIVE_INT32);
        auto r_strain_idx =
            read_dataset_flat<int32_t>(file_id, "local_strain_entry_indices", H5T_NATIVE_INT32);

        if (rank == 0) {
            all_steps = std::move(r_steps);
            all_times = std::move(r_times);
            const size_t n_samples = all_steps.size();
            if (settings_.fields.displacement)
                all_disp.assign(n_samples * n_sta * 3, 0.0);
            if (settings_.fields.velocity)
                all_vel.assign(n_samples * n_sta * 3, 0.0);
            if (settings_.fields.acceleration)
                all_acc.assign(n_samples * n_sta * 3, 0.0);
            if (settings_.fields.strain)
                all_strain.assign(n_samples * n_str * 6, 0.0);
        } else if (r_steps != all_steps) {
            throw std::runtime_error("Station shard step mismatch on rank " +
                                     std::to_string(rank));
        }

        const size_t n_samples = all_steps.size();
        const size_t n_local_cont = r_cont.size();
        const size_t n_local_strain = r_strain_idx.size();

        auto merge_vec = [&](const char* name, std::vector<double>& dst) {
            if (n_local_cont == 0 || n_samples == 0)
                return;
            auto raw = read_dataset_flat<double>(file_id, name, H5T_NATIVE_DOUBLE);
            for (size_t s = 0; s < n_samples; ++s) {
                for (size_t i = 0; i < n_local_cont; ++i) {
                    const size_t gidx = static_cast<size_t>(r_cont[i]);
                    std::copy_n(raw.begin() + (s * n_local_cont + i) * 3, 3,
                                dst.begin() + (s * n_sta + gidx) * 3);
                }
            }
        };
        if (settings_.fields.displacement)
            merge_vec("displacement", all_disp);
        if (settings_.fields.velocity)
            merge_vec("velocity", all_vel);
        if (settings_.fields.acceleration)
            merge_vec("acceleration", all_acc);
        if (settings_.fields.strain && n_local_strain > 0 && n_samples > 0) {
            auto raw = read_dataset_flat<double>(file_id, "strain", H5T_NATIVE_DOUBLE);
            for (size_t s = 0; s < n_samples; ++s) {
                for (size_t i = 0; i < n_local_strain; ++i) {
                    const size_t gidx = static_cast<size_t>(r_strain_idx[i]);
                    std::copy_n(raw.begin() + (s * n_local_strain + i) * 6, 6,
                                all_strain.begin() + (s * n_str + gidx) * 6);
                }
            }
        }
    }

    write_final_file(all_steps, all_times, all_disp, all_vel, all_acc, all_strain);
    for (int rank = 0; rank < effective_nprocs_; ++rank) {
        std::error_code ec;
        std::filesystem::remove(shard_path(rank), ec);
    }
}

}  // namespace sem
