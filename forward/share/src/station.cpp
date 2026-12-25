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

#include "sem/attenuation.hpp"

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
    if (mask.stress)
        append("stress");
    if (mask.rotation)
        append("rotation");
    if (mask.divergence)
        append("divergence");
    if (mask.pressure)
        append("pressure");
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

void evaluate_displacement_gradient(const std::vector<sem::Real>& rank_node_displacement,
                                    const std::vector<int32_t>& local_cell2rank_node,
                                    int local_cell, int n_node, const sem::Real* grad_weights,
                                    double out_grad[3][3]) {
    const size_t map_base = static_cast<size_t>(local_cell) * static_cast<size_t>(n_node);
    const size_t ref_dof = static_cast<size_t>(local_cell2rank_node[map_base]) * 3;
    const double u_ref0 = static_cast<double>(rank_node_displacement[ref_dof + 0]);
    const double u_ref1 = static_cast<double>(rank_node_displacement[ref_dof + 1]);
    const double u_ref2 = static_cast<double>(rank_node_displacement[ref_dof + 2]);

    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            out_grad[a][b] = 0.0;

    for (int n = 0; n < n_node; ++n) {
        const size_t dof = static_cast<size_t>(local_cell2rank_node[map_base + n]) * 3;
        // Gradient weights sum to zero; subtract node 0 to prevent FP32 cancellation.
        const double ux = static_cast<double>(rank_node_displacement[dof + 0]) - u_ref0;
        const double uy = static_cast<double>(rank_node_displacement[dof + 1]) - u_ref1;
        const double uz = static_cast<double>(rank_node_displacement[dof + 2]) - u_ref2;
        const double gx = static_cast<double>(grad_weights[n * 3 + 0]);
        const double gy = static_cast<double>(grad_weights[n * 3 + 1]);
        const double gz = static_cast<double>(grad_weights[n * 3 + 2]);
        out_grad[0][0] += ux * gx;
        out_grad[0][1] += ux * gy;
        out_grad[0][2] += ux * gz;
        out_grad[1][0] += uy * gx;
        out_grad[1][1] += uy * gy;
        out_grad[1][2] += uy * gz;
        out_grad[2][0] += uz * gx;
        out_grad[2][1] += uz * gy;
        out_grad[2][2] += uz * gz;
    }
}

void evaluate_stress_voigt(const RankData& part, int local_cell, int n_node,
                           const sem::Real* basis_weights, const double strain_voigt[6],
                           double divergence, double out_stress[6]) {
    const size_t elem_node_base = static_cast<size_t>(local_cell) * static_cast<size_t>(n_node);
    double lambda_val = 0.0;
    double mu_val = 0.0;
    for (int n = 0; n < n_node; ++n) {
        const double weight = static_cast<double>(basis_weights[n]);
        lambda_val += weight * static_cast<double>(part.lambda_[elem_node_base + n]);
        mu_val += weight * static_cast<double>(part.mu_[elem_node_base + n]);
    }
    out_stress[0] = lambda_val * divergence + 2.0 * mu_val * strain_voigt[0];
    out_stress[1] = lambda_val * divergence + 2.0 * mu_val * strain_voigt[1];
    out_stress[2] = lambda_val * divergence + 2.0 * mu_val * strain_voigt[2];
    out_stress[3] = 2.0 * mu_val * strain_voigt[3];
    out_stress[4] = 2.0 * mu_val * strain_voigt[4];
    out_stress[5] = 2.0 * mu_val * strain_voigt[5];

    const bool is_pml_cell = !part.pml_region.empty() &&
                             static_cast<size_t>(local_cell) < part.pml_region.size() &&
                             part.pml_region[local_cell] != 0;
    if (part.has_attenuation && !part.rmemory_sls.empty() && !is_pml_cell) {
        double memory_sum[SLS::VOIGT_COMPONENTS] = {};
        for (int n = 0; n < n_node; ++n) {
            const double weight = static_cast<double>(basis_weights[n]);
            const size_t node_idx = elem_node_base + static_cast<size_t>(n);
            for (int mechanism = 0; mechanism < SLS::N_SLS; ++mechanism) {
                for (int comp = 0; comp < SLS::VOIGT_COMPONENTS; ++comp) {
                    memory_sum[comp] +=
                        weight *
                        static_cast<double>(
                            part.rmemory_sls[SLS::sls_memory_offset(node_idx, mechanism, comp)]);
                }
            }
        }
        out_stress[0] -= memory_sum[SLS::DEVIATORIC_XX] + memory_sum[SLS::TRACE];
        out_stress[1] -= memory_sum[SLS::DEVIATORIC_YY] + memory_sum[SLS::TRACE];
        out_stress[2] += memory_sum[SLS::DEVIATORIC_XX] + memory_sum[SLS::DEVIATORIC_YY] -
                         memory_sum[SLS::TRACE];
        out_stress[3] -= memory_sum[SLS::XY];
        out_stress[4] -= memory_sum[SLS::XZ];
        out_stress[5] -= memory_sum[SLS::YZ];
    }
}

void append_double_values(std::vector<double>& target, const std::vector<sem::Real>& source) {
    for (sem::Real value : source)
        target.push_back(static_cast<double>(value));
}

void scatter_field_to_global(const std::vector<double>& src,
                             const std::vector<int32_t>& local_indices, size_t n_samples,
                             size_t n_global_cols, size_t ncomp, std::vector<double>& dst) {
    dst.assign(n_samples * n_global_cols * ncomp, 0.0);
    const size_t n_local = local_indices.size();
    for (size_t s = 0; s < n_samples; ++s) {
        for (size_t i = 0; i < n_local; ++i) {
            const size_t gidx = static_cast<size_t>(local_indices[i]);
            std::copy_n(src.begin() + (s * n_local + i) * ncomp, ncomp,
                        dst.begin() + (s * n_global_cols + gidx) * ncomp);
        }
    }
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

    if (settings_.fields.any_element_local()) {
        if (settings_.fields.needs_constitutive() &&
            settings_.strain_weights.size() <
                static_cast<size_t>(settings_.n_strain_entries) * static_cast<size_t>(n_node_)) {
            throw std::runtime_error(
                "StationRecorder: stress/pressure output requires strain_weights");
        }
        for (int entry_idx = 0; entry_idx < settings_.n_strain_entries; ++entry_idx) {
            const auto found = global_to_local.find(settings_.strain_cell_ids[entry_idx]);
            if (found == global_to_local.end())
                continue;
            local_strain_entry_indices_.push_back(entry_idx);
            local_strain_cells_.push_back(found->second);
            const size_t grad_stride = static_cast<size_t>(n_node_) * 3;
            const size_t grad_offset = static_cast<size_t>(entry_idx) * grad_stride;
            local_strain_grad_weights_.insert(
                local_strain_grad_weights_.end(),
                settings_.strain_grad_weights.begin() + grad_offset,
                settings_.strain_grad_weights.begin() + grad_offset + grad_stride);
            if (settings_.fields.needs_constitutive()) {
                const size_t weight_stride = static_cast<size_t>(n_node_);
                const size_t weight_offset = static_cast<size_t>(entry_idx) * weight_stride;
                local_strain_weights_.insert(
                    local_strain_weights_.end(), settings_.strain_weights.begin() + weight_offset,
                    settings_.strain_weights.begin() + weight_offset + weight_stride);
            }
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
    if (settings_.fields.any_element_local()) {
        if (settings_.fields.needs_constitutive() && (part.lambda_.empty() || part.mu_.empty())) {
            throw std::runtime_error(
                "StationRecorder: stress/pressure output requires lambda and mu arrays");
        }
        for (size_t i = 0; i < n_local_strain; ++i) {
            double grad[3][3];
            evaluate_displacement_gradient(
                displacement, part.local_cell2rank_node, local_strain_cells_[i], n_node_,
                local_strain_grad_weights_.data() + i * n_node_ * 3, grad);

            const double divergence = grad[0][0] + grad[1][1] + grad[2][2];
            double strain_voigt[6] = {
                grad[0][0],
                grad[1][1],
                grad[2][2],
                0.5 * (grad[0][1] + grad[1][0]),
                0.5 * (grad[0][2] + grad[2][0]),
                0.5 * (grad[1][2] + grad[2][1]),
            };

            if (settings_.fields.strain) {
                strain_samples_.insert(strain_samples_.end(), strain_voigt, strain_voigt + 6);
            }
            if (settings_.fields.rotation) {
                double rotation[3] = {
                    0.5 * (grad[2][1] - grad[1][2]),
                    0.5 * (grad[0][2] - grad[2][0]),
                    0.5 * (grad[1][0] - grad[0][1]),
                };
                rotation_samples_.insert(rotation_samples_.end(), rotation, rotation + 3);
            }
            if (settings_.fields.divergence) {
                divergence_samples_.push_back(divergence);
            }
            if (settings_.fields.needs_constitutive()) {
                double stress_voigt[6];
                evaluate_stress_voigt(part, local_strain_cells_[i], n_node_,
                                      local_strain_weights_.data() + i * n_node_, strain_voigt,
                                      divergence, stress_voigt);
                if (settings_.fields.stress) {
                    stress_samples_.insert(stress_samples_.end(), stress_voigt, stress_voigt + 6);
                }
                if (settings_.fields.pressure) {
                    const double pressure =
                        -(stress_voigt[0] + stress_voigt[1] + stress_voigt[2]) / 3.0;
                    pressure_samples_.push_back(pressure);
                }
            }
        }
    }
}

void StationRecorder::append_sample(int step, double time_s, const StationSampleBatch& batch) {
    steps_.push_back(step);
    times_s_.push_back(time_s);
    if (settings_.fields.displacement)
        append_double_values(disp_samples_, batch.displacement);
    if (settings_.fields.velocity)
        append_double_values(vel_samples_, batch.velocity);
    if (settings_.fields.acceleration)
        append_double_values(acc_samples_, batch.acceleration);
    if (settings_.fields.strain)
        append_double_values(strain_samples_, batch.strain);
    if (settings_.fields.stress)
        append_double_values(stress_samples_, batch.stress);
    if (settings_.fields.rotation)
        append_double_values(rotation_samples_, batch.rotation);
    if (settings_.fields.divergence)
        append_double_values(divergence_samples_, batch.divergence);
    if (settings_.fields.pressure)
        append_double_values(pressure_samples_, batch.pressure);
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
        if (settings_.fields.stress)
            write_dataset_nd(file_id, "stress", stress_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_strain, 6});
        if (settings_.fields.rotation)
            write_dataset_nd(file_id, "rotation", rotation_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_strain, 3});
        if (settings_.fields.divergence)
            write_dataset_nd(file_id, "divergence", divergence_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_strain, 1});
        if (settings_.fields.pressure)
            write_dataset_nd(file_id, "pressure", pressure_samples_, H5T_NATIVE_DOUBLE,
                             H5T_NATIVE_DOUBLE, {n_samples, n_local_strain, 1});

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
    stress_samples_.clear();
    rotation_samples_.clear();
    divergence_samples_.clear();
    pressure_samples_.clear();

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

    auto load_field = [&](const char* name, size_t ncomp,
                          const std::vector<int32_t>& local_indices, std::vector<double>& target) {
        if (H5Lexists(file_id, name, H5P_DEFAULT) <= 0)
            return;
        std::vector<hsize_t> dims;
        auto raw = read_dataset_flat<double>(file_id, name, H5T_NATIVE_DOUBLE, &dims);
        if (dims.size() != 3 || dims[2] != ncomp)
            throw std::runtime_error(std::string("Invalid shape for station field ") + name);
        const size_t cols = static_cast<size_t>(dims[1]);
        const size_t n_local = local_indices.size();
        target.assign(keep_count * n_local * ncomp, 0.0);
        if (use_shard) {
            if (cols != n_local)
                throw std::runtime_error(std::string("Station shard column mismatch for ") + name);
            std::copy_n(raw.begin(), keep_count * cols * ncomp, target.begin());
        } else {
            for (size_t s = 0; s < keep_count; ++s) {
                for (size_t i = 0; i < n_local; ++i) {
                    const size_t gidx = static_cast<size_t>(local_indices[i]);
                    const size_t src = (s * cols + gidx) * ncomp;
                    const size_t dst = (s * n_local + i) * ncomp;
                    std::copy_n(raw.begin() + src, ncomp, target.begin() + dst);
                }
            }
        }
    };

    if (settings_.fields.displacement)
        load_field("displacement", 3, local_station_indices_, disp_samples_);
    if (settings_.fields.velocity)
        load_field("velocity", 3, local_station_indices_, vel_samples_);
    if (settings_.fields.acceleration)
        load_field("acceleration", 3, local_station_indices_, acc_samples_);
    if (settings_.fields.strain)
        load_field("strain", 6, local_strain_entry_indices_, strain_samples_);
    if (settings_.fields.stress)
        load_field("stress", 6, local_strain_entry_indices_, stress_samples_);
    if (settings_.fields.rotation)
        load_field("rotation", 3, local_strain_entry_indices_, rotation_samples_);
    if (settings_.fields.divergence)
        load_field("divergence", 1, local_strain_entry_indices_, divergence_samples_);
    if (settings_.fields.pressure)
        load_field("pressure", 1, local_strain_entry_indices_, pressure_samples_);
}

void StationRecorder::write_final_file(
    const std::vector<int32_t>& all_steps, const std::vector<double>& all_times,
    const std::vector<double>& all_disp, const std::vector<double>& all_vel,
    const std::vector<double>& all_acc, const std::vector<double>& all_strain,
    const std::vector<double>& all_stress, const std::vector<double>& all_rotation,
    const std::vector<double>& all_divergence, const std::vector<double>& all_pressure) const {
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
        if (settings_.fields.strain)
            write_dataset_nd(file_id, "strain", all_strain, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_str, 6});
        if (settings_.fields.stress)
            write_dataset_nd(file_id, "stress", all_stress, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_str, 6});
        if (settings_.fields.rotation)
            write_dataset_nd(file_id, "rotation", all_rotation, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_str, 3});
        if (settings_.fields.divergence)
            write_dataset_nd(file_id, "divergence", all_divergence, field_file_type,
                             H5T_NATIVE_DOUBLE, {n_samples, n_str, 1});
        if (settings_.fields.pressure)
            write_dataset_nd(file_id, "pressure", all_pressure, field_file_type, H5T_NATIVE_DOUBLE,
                             {n_samples, n_str, 1});

        if (settings_.fields.any_element_local()) {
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

    std::vector<double> all_disp, all_vel, all_acc;
    std::vector<double> all_strain, all_stress, all_rotation, all_divergence, all_pressure;

    if (settings_.fields.displacement)
        scatter_field_to_global(disp_samples_, local_station_indices_, n_samples, n_sta, 3,
                                all_disp);
    if (settings_.fields.velocity)
        scatter_field_to_global(vel_samples_, local_station_indices_, n_samples, n_sta, 3,
                                all_vel);
    if (settings_.fields.acceleration)
        scatter_field_to_global(acc_samples_, local_station_indices_, n_samples, n_sta, 3,
                                all_acc);
    if (settings_.fields.strain)
        scatter_field_to_global(strain_samples_, local_strain_entry_indices_, n_samples, n_str, 6,
                                all_strain);
    if (settings_.fields.stress)
        scatter_field_to_global(stress_samples_, local_strain_entry_indices_, n_samples, n_str, 6,
                                all_stress);
    if (settings_.fields.rotation)
        scatter_field_to_global(rotation_samples_, local_strain_entry_indices_, n_samples, n_str,
                                3, all_rotation);
    if (settings_.fields.divergence)
        scatter_field_to_global(divergence_samples_, local_strain_entry_indices_, n_samples, n_str,
                                1, all_divergence);
    if (settings_.fields.pressure)
        scatter_field_to_global(pressure_samples_, local_strain_entry_indices_, n_samples, n_str,
                                1, all_pressure);

    write_final_file(steps_, times_s_, all_disp, all_vel, all_acc, all_strain, all_stress,
                     all_rotation, all_divergence, all_pressure);
    std::error_code ec;
    std::filesystem::remove(shard_path(rank_), ec);
}

void StationRecorder::merge_shards_on_rank0() const {
    if (rank_ != 0)
        return;

    std::vector<int32_t> all_steps;
    std::vector<double> all_times;
    std::vector<double> all_disp, all_vel, all_acc;
    std::vector<double> all_strain, all_stress, all_rotation, all_divergence, all_pressure;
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
            if (settings_.fields.stress)
                all_stress.assign(n_samples * n_str * 6, 0.0);
            if (settings_.fields.rotation)
                all_rotation.assign(n_samples * n_str * 3, 0.0);
            if (settings_.fields.divergence)
                all_divergence.assign(n_samples * n_str * 1, 0.0);
            if (settings_.fields.pressure)
                all_pressure.assign(n_samples * n_str * 1, 0.0);
        } else if (r_steps != all_steps) {
            throw std::runtime_error("Station shard step mismatch on rank " +
                                     std::to_string(rank));
        }

        const size_t n_samples = all_steps.size();
        auto merge_field = [&](const char* name, size_t ncomp,
                               const std::vector<int32_t>& local_indices, size_t n_global_cols,
                               std::vector<double>& dst) {
            const size_t n_local = local_indices.size();
            if (n_local == 0 || n_samples == 0)
                return;
            auto raw = read_dataset_flat<double>(file_id, name, H5T_NATIVE_DOUBLE);
            for (size_t s = 0; s < n_samples; ++s) {
                for (size_t i = 0; i < n_local; ++i) {
                    const size_t gidx = static_cast<size_t>(local_indices[i]);
                    std::copy_n(raw.begin() + (s * n_local + i) * ncomp, ncomp,
                                dst.begin() + (s * n_global_cols + gidx) * ncomp);
                }
            }
        };

        if (settings_.fields.displacement)
            merge_field("displacement", 3, r_cont, n_sta, all_disp);
        if (settings_.fields.velocity)
            merge_field("velocity", 3, r_cont, n_sta, all_vel);
        if (settings_.fields.acceleration)
            merge_field("acceleration", 3, r_cont, n_sta, all_acc);
        if (settings_.fields.strain)
            merge_field("strain", 6, r_strain_idx, n_str, all_strain);
        if (settings_.fields.stress)
            merge_field("stress", 6, r_strain_idx, n_str, all_stress);
        if (settings_.fields.rotation)
            merge_field("rotation", 3, r_strain_idx, n_str, all_rotation);
        if (settings_.fields.divergence)
            merge_field("divergence", 1, r_strain_idx, n_str, all_divergence);
        if (settings_.fields.pressure)
            merge_field("pressure", 1, r_strain_idx, n_str, all_pressure);
    }

    write_final_file(all_steps, all_times, all_disp, all_vel, all_acc, all_strain, all_stress,
                     all_rotation, all_divergence, all_pressure);
    for (int rank = 0; rank < effective_nprocs_; ++rank) {
        std::error_code ec;
        std::filesystem::remove(shard_path(rank), ec);
    }
}

}  // namespace sem
