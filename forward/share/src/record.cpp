// forward/share/src/record.cpp
#include "sem/record.hpp"

#include <hdf5.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace sem {

namespace {

inline hid_t select_precision_type(bool use_float32) noexcept {
    return use_float32 ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE;
}

void write_scalar_attr(hid_t loc_id, const std::string& name, hid_t type_id, const void* value) {
    hid_t attr_space = H5Screate(H5S_SCALAR);
    if (attr_space < 0)
        throw std::runtime_error("H5Screate failed for attr: " + name);
    hid_t attr_id =
        H5Acreate2(loc_id, name.c_str(), type_id, attr_space, H5P_DEFAULT, H5P_DEFAULT);
    if (attr_id < 0) {
        H5Sclose(attr_space);
        throw std::runtime_error("H5Acreate2 failed for attr: " + name);
    }
    herr_t status = H5Awrite(attr_id, type_id, value);
    H5Aclose(attr_id);
    H5Sclose(attr_space);
    if (status < 0)
        throw std::runtime_error("H5Awrite failed for attr: " + name);
}

void write_string_attr(hid_t loc_id, const std::string& name, const std::string& value) {
    hid_t str_type = H5Tcopy(H5T_C_S1);
    H5Tset_size(str_type, value.empty() ? 1 : value.size());
    if (value.empty())
        H5Tset_strpad(str_type, H5T_STR_NULLTERM);
    hid_t attr_space = H5Screate(H5S_SCALAR);
    hid_t attr_id =
        H5Acreate2(loc_id, name.c_str(), str_type, attr_space, H5P_DEFAULT, H5P_DEFAULT);
    if (attr_id < 0) {
        H5Sclose(attr_space);
        H5Tclose(str_type);
        throw std::runtime_error("H5Acreate2 failed for string attr: " + name);
    }
    const char empty_byte = '\0';
    herr_t status = H5Awrite(attr_id, str_type, value.empty() ? &empty_byte : value.c_str());
    H5Aclose(attr_id);
    H5Sclose(attr_space);
    H5Tclose(str_type);
    if (status < 0)
        throw std::runtime_error("H5Awrite failed for string attr: " + name);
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

void write_field_4d(hid_t file_id, const std::string& name, int ncomp, hsize_t n_output_cell,
                    int n_node, bool use_float32, const sem::Real* data) {
    if (data == nullptr)
        return;

    constexpr int ndim = 4;
    hsize_t dims[4] = {1, n_output_cell, static_cast<hsize_t>(n_node),
                       static_cast<hsize_t>(ncomp)};
    hid_t space = H5Screate_simple(ndim, dims, nullptr);
    if (space < 0)
        throw std::runtime_error("H5Screate_simple failed for " + name);

    // Uncompressed contiguous layout (H5P_DEFAULT)
    hid_t write_type = select_precision_type(use_float32);
    hid_t dset = H5Dcreate2(file_id, name.c_str(), write_type, space, H5P_DEFAULT, H5P_DEFAULT,
                            H5P_DEFAULT);
    if (dset < 0) {
        H5Sclose(space);
        throw std::runtime_error("H5Dcreate2 failed for " + name);
    }
    H5Sclose(space);

    const herr_t status =
        H5Dwrite(dset, sem::single_precision ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE, H5S_ALL,
                 H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(dset);
    if (status < 0)
        throw std::runtime_error("H5Dwrite failed for " + name);
}

template <typename T>
void write_1d_dataset(hid_t file_id, const std::string& name, const std::vector<T>& values,
                      hid_t native_type) {
    if (values.empty())
        return;
    hsize_t dims[1] = {static_cast<hsize_t>(values.size())};
    hid_t space = H5Screate_simple(1, dims, nullptr);
    if (space < 0)
        throw std::runtime_error("H5Screate_simple failed for " + name);
    hid_t dset = H5Dcreate2(file_id, name.c_str(), native_type, space, H5P_DEFAULT, H5P_DEFAULT,
                            H5P_DEFAULT);
    if (dset < 0) {
        H5Sclose(space);
        throw std::runtime_error("H5Dcreate2 failed for " + name);
    }
    H5Sclose(space);
    const herr_t status =
        H5Dwrite(dset, native_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
    H5Dclose(dset);
    if (status < 0)
        throw std::runtime_error("H5Dwrite failed for " + name);
}

}  // anonymous namespace

RecordWriter::RecordWriter(const std::string& output_dir, int rank,
                           const std::vector<int32_t>& output_cell_local,
                           const std::vector<int64_t>& output_cell_global_ids, int n_local_cell,
                           int ngll, const WavefieldOutputSettings& settings,
                           int source_partition_start, int source_partition_count)
    : output_dir_(output_dir),
      rank_(rank),
      output_cell_local_(output_cell_local),
      output_cell_global_ids_(output_cell_global_ids),
      n_local_cell_(n_local_cell),
      n_node_(ngll * ngll * ngll),
      settings_(settings),
      use_float32_(settings.precision != "float64"),
      source_partition_start_(source_partition_start),
      source_partition_count_(source_partition_count),
      cell_scope_(settings.include_pml ? "all_local_cells" : "interior_cells"),
      fields_csv_(format_fields_csv(settings.fields)) {
    if (output_cell_local_.size() != output_cell_global_ids_.size()) {
        throw std::runtime_error(
            "RecordWriter: output_cell_local and output_cell_global_ids size mismatch");
    }
}

RecordWriter::~RecordWriter() = default;

void RecordWriter::write_map() const {
    std::filesystem::create_directories(output_dir_);
    const std::string filepath = output_dir_ + "/wavefield_map_" + std::to_string(rank_) + ".h5";
    const std::string tmp_path = filepath + ".tmp";

    hid_t file_id = H5Fcreate(tmp_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("H5Fcreate failed: " + tmp_path);
    }

    try {
        int ngll_axis = 1;
        while (ngll_axis * ngll_axis * ngll_axis < n_node_)
            ++ngll_axis;
        const int n_output_cell = static_cast<int>(output_cell_local_.size());
        const int include_pml_flag = settings_.include_pml ? 1 : 0;

        write_scalar_attr(file_id, "rank", H5T_NATIVE_INT, &rank_);
        write_scalar_attr(file_id, "ngll", H5T_NATIVE_INT, &ngll_axis);
        write_scalar_attr(file_id, "n_local_cell", H5T_NATIVE_INT, &n_local_cell_);
        write_scalar_attr(file_id, "n_output_cell", H5T_NATIVE_INT, &n_output_cell);
        write_scalar_attr(file_id, "include_pml", H5T_NATIVE_INT, &include_pml_flag);
        write_string_attr(file_id, "cell_scope", cell_scope_);
        write_string_attr(file_id, "fields", fields_csv_);
        write_string_attr(file_id, "precision", use_float32_ ? "float32" : "float64");
        write_scalar_attr(file_id, "source_partition_start", H5T_NATIVE_INT,
                          &source_partition_start_);
        write_scalar_attr(file_id, "source_partition_count", H5T_NATIVE_INT,
                          &source_partition_count_);

        if (!output_cell_local_.empty()) {
            write_1d_dataset(file_id, "output_cell_local", output_cell_local_, H5T_NATIVE_INT32);
            write_1d_dataset(file_id, "output_cell_global_ids", output_cell_global_ids_,
                             H5T_NATIVE_INT64);
        }

        if (H5Fclose(file_id) < 0)
            throw std::runtime_error("H5Fclose failed: " + tmp_path);
        file_id = -1;
        std::filesystem::rename(tmp_path, filepath);
    } catch (...) {
        if (file_id >= 0)
            H5Fclose(file_id);
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        throw;
    }
}

void RecordWriter::write_step(int step, double time_s, const sem::Real* displacement,
                              const sem::Real* velocity, const sem::Real* acceleration,
                              const sem::Real* strain) {
    if (output_cell_local_.empty())
        return;

    std::filesystem::create_directories(output_dir_);
    const std::string filepath =
        output_dir_ + "/record_" + std::to_string(rank_) + "_" + std::to_string(step) + ".h5";

    hid_t file_id = H5Fcreate(filepath.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("H5Fcreate failed: " + filepath);
    }

    try {
        int ngll_axis = 1;
        while (ngll_axis * ngll_axis * ngll_axis < n_node_)
            ++ngll_axis;
        const int n_output_cell = static_cast<int>(output_cell_local_.size());
        const int include_pml_flag = settings_.include_pml ? 1 : 0;

        write_scalar_attr(file_id, "rank", H5T_NATIVE_INT, &rank_);
        write_scalar_attr(file_id, "step", H5T_NATIVE_INT, &step);
        write_scalar_attr(file_id, "time_s", H5T_NATIVE_DOUBLE, &time_s);
        write_scalar_attr(file_id, "ngll", H5T_NATIVE_INT, &ngll_axis);
        write_scalar_attr(file_id, "n_output_cell", H5T_NATIVE_INT, &n_output_cell);
        write_scalar_attr(file_id, "include_pml", H5T_NATIVE_INT, &include_pml_flag);
        write_string_attr(file_id, "cell_scope", cell_scope_);
        write_string_attr(file_id, "fields", fields_csv_);
        write_string_attr(file_id, "precision", use_float32_ ? "float32" : "float64");
        write_scalar_attr(file_id, "source_partition_start", H5T_NATIVE_INT,
                          &source_partition_start_);
        write_scalar_attr(file_id, "source_partition_count", H5T_NATIVE_INT,
                          &source_partition_count_);

        const hsize_t count = static_cast<hsize_t>(output_cell_local_.size());
        if (settings_.fields.displacement) {
            if (displacement == nullptr)
                throw std::runtime_error("RecordWriter: displacement enabled but pointer is null");
            write_field_4d(file_id, "displacement", 3, count, n_node_, use_float32_, displacement);
        }
        if (settings_.fields.velocity) {
            if (velocity == nullptr)
                throw std::runtime_error("RecordWriter: velocity enabled but pointer is null");
            write_field_4d(file_id, "velocity", 3, count, n_node_, use_float32_, velocity);
        }
        if (settings_.fields.acceleration) {
            if (acceleration == nullptr)
                throw std::runtime_error("RecordWriter: acceleration enabled but pointer is null");
            write_field_4d(file_id, "acceleration", 3, count, n_node_, use_float32_, acceleration);
        }
        if (settings_.fields.strain) {
            if (strain == nullptr)
                throw std::runtime_error("RecordWriter: strain enabled but pointer is null");
            write_field_4d(file_id, "strain", 6, count, n_node_, use_float32_, strain);
        }

        if (H5Fclose(file_id) < 0)
            throw std::runtime_error("H5Fclose failed: " + filepath);
    } catch (...) {
        H5Fclose(file_id);
        throw;
    }
}

}  // namespace sem
