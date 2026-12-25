/// Verify that Stage 2 wavefield and station outputs are finite and nonzero.

#include <hdf5.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool verify_dataset(hid_t file, const char* path) {
    hid_t dataset = H5Dopen2(file, path, H5P_DEFAULT);
    if (dataset < 0)
        return false;
    hid_t dataspace = H5Dget_space(dataset);
    int rank = H5Sget_simple_extent_ndims(dataspace);
    std::vector<hsize_t> dimensions(rank);
    H5Sget_simple_extent_dims(dataspace, dimensions.data(), nullptr);
    std::size_t value_count = 1;
    for (hsize_t dimension : dimensions)
        value_count *= dimension;
    std::vector<double> values(value_count);
    bool read_ok =
        H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0;
    H5Sclose(dataspace);
    H5Dclose(dataset);
    if (!read_ok || value_count == 0)
        return false;
    bool has_nonzero_value = false;
    for (double value : values) {
        if (!std::isfinite(value))
            return false;
        has_nonzero_value = has_nonzero_value || value != 0.0;
    }
    return has_nonzero_value;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path output_directory = argc > 1 ? argv[1] : "output";
    std::filesystem::path map_path = output_directory / "wavefield_map_0.h5";
    std::filesystem::path stations_path = output_directory / "stations.h5";
    if (!std::filesystem::is_regular_file(map_path)) {
        std::cerr << "Missing wavefield map: " << map_path << '\n';
        return 1;
    }
    if (!std::filesystem::is_regular_file(stations_path)) {
        std::cerr << "Missing station output: " << stations_path << '\n';
        return 1;
    }

    int record_count = 0;
    bool any_nonzero_disp = false;
    bool any_nonzero_strain = false;
    for (const auto& entry : std::filesystem::directory_iterator(output_directory)) {
        std::string name = entry.path().filename().string();
        if (!entry.is_regular_file() || name.rfind("record_0_", 0) != 0)
            continue;
        hid_t file = H5Fopen(entry.path().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (file < 0) {
            std::cerr << "Failed to open " << entry.path() << '\n';
            return 1;
        }
        any_nonzero_disp = any_nonzero_disp || verify_dataset(file, "displacement");
        any_nonzero_strain = any_nonzero_strain || verify_dataset(file, "strain");
        H5Fclose(file);
        ++record_count;
    }
    if (record_count == 0 || !any_nonzero_disp || !any_nonzero_strain) {
        std::cerr << "Invalid wavefield records in " << output_directory
                  << " (count=" << record_count << ", disp=" << any_nonzero_disp
                  << ", strain=" << any_nonzero_strain << ")\n";
        return 1;
    }

    hid_t stations = H5Fopen(stations_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (stations < 0) {
        std::cerr << "Failed to open " << stations_path << '\n';
        return 1;
    }
    bool stations_ok =
        verify_dataset(stations, "displacement") && verify_dataset(stations, "strain");
    H5Fclose(stations);
    if (!stations_ok) {
        std::cerr << "Invalid station output in " << stations_path << '\n';
        return 1;
    }

    std::cout
        << "Verified " << record_count
        << " wavefield record(s) and stations.h5: displacement & strain finite and nonzero\n";
    return 0;
}
