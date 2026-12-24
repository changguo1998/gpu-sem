// tests/test_record.cpp — configurable RecordWriter tests
#include <hdf5.h>

#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <string>
#include <vector>

#include "sem/record.hpp"

using namespace sem;

TEST_CASE("RecordWriter writes map and configurable subset of fields", "[record]") {
    const std::string output_dir = "test_record_output_subset";
    std::filesystem::remove_all(output_dir);

    constexpr int ngll = 2;
    constexpr int n_node = ngll * ngll * ngll;
    std::vector<int32_t> output_cells = {2, 0};
    std::vector<int64_t> global_ids = {12, 10};

    WavefieldOutputSettings settings;
    settings.enabled = true;
    settings.fields = {true, false, false, true};  // displacement + strain
    settings.dt_s = 0.01;
    settings.stride = 2;
    settings.precision = "float64";
    settings.include_pml = false;

    RecordWriter writer(output_dir, 3, output_cells, global_ids, 4, ngll, settings, 3, 1);
    writer.write_map();

    std::vector<sem::Real> disp(output_cells.size() * n_node * 3, 1.5);
    std::vector<sem::Real> strain(output_cells.size() * n_node * 6, -0.25);
    writer.write_step(4, 0.04, disp.data(), nullptr, nullptr, strain.data());

    const std::string map_path = output_dir + "/wavefield_map_3.h5";
    const std::string rec_path = output_dir + "/record_3_4.h5";
    REQUIRE(std::filesystem::exists(map_path));
    REQUIRE(std::filesystem::exists(rec_path));

    hid_t map_file = H5Fopen(map_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(map_file >= 0);
    REQUIRE(H5Lexists(map_file, "output_cell_local", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(map_file, "output_cell_global_ids", H5P_DEFAULT) > 0);
    H5Fclose(map_file);

    hid_t rec_file = H5Fopen(rec_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(rec_file >= 0);
    REQUIRE(H5Lexists(rec_file, "displacement", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "strain", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "velocity", H5P_DEFAULT) == 0);
    REQUIRE(H5Lexists(rec_file, "acceleration", H5P_DEFAULT) == 0);

    for (const char* name : {"displacement", "strain"}) {
        hid_t dset = H5Dopen2(rec_file, name, H5P_DEFAULT);
        REQUIRE(dset >= 0);
        hid_t plist = H5Dget_create_plist(dset);
        REQUIRE(H5Pget_nfilters(plist) == 0);
        hid_t dtype = H5Dget_type(dset);
        REQUIRE(H5Tget_size(dtype) == sizeof(double));
        hid_t space = H5Dget_space(dset);
        hsize_t dims[4] = {};
        REQUIRE(H5Sget_simple_extent_ndims(space) == 4);
        H5Sget_simple_extent_dims(space, dims, nullptr);
        REQUIRE(dims[0] == 1);
        REQUIRE(dims[1] == output_cells.size());
        REQUIRE(dims[2] == n_node);
        REQUIRE(dims[3] == (std::string(name) == "strain" ? 6 : 3));
        H5Sclose(space);
        H5Tclose(dtype);
        H5Pclose(plist);
        H5Dclose(dset);
    }
    H5Fclose(rec_file);
    std::filesystem::remove_all(output_dir);
}

TEST_CASE("RecordWriter defaults to float32 and skips empty step files", "[record]") {
    const std::string output_dir = "test_record_output_f32";
    std::filesystem::remove_all(output_dir);

    constexpr int ngll = 2;
    constexpr int n_node = ngll * ngll * ngll;

    WavefieldOutputSettings settings;
    settings.enabled = true;
    settings.fields = {false, true, false, false};  // velocity only
    settings.dt_s = 0.01;
    settings.stride = 1;
    settings.precision = "float32";
    settings.include_pml = true;

    RecordWriter empty_writer(output_dir, 0, {}, {}, 2, ngll, settings, 0, 1);
    empty_writer.write_map();
    empty_writer.write_step(0, 0.0);
    REQUIRE(std::filesystem::exists(output_dir + "/wavefield_map_0.h5"));
    REQUIRE_FALSE(std::filesystem::exists(output_dir + "/record_0_0.h5"));

    RecordWriter writer(output_dir, 1, {0}, {5}, 1, ngll, settings, 1, 1);
    writer.write_map();
    std::vector<sem::Real> vel(n_node * 3, 2.0);
    writer.write_step(2, 0.02, nullptr, vel.data(), nullptr, nullptr);

    const std::string rec_path = output_dir + "/record_1_2.h5";
    REQUIRE(std::filesystem::exists(rec_path));
    hid_t file = H5Fopen(rec_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    hid_t dset = H5Dopen2(file, "velocity", H5P_DEFAULT);
    REQUIRE(dset >= 0);
    hid_t dtype = H5Dget_type(dset);
    REQUIRE(H5Tget_size(dtype) == sizeof(float));
    H5Tclose(dtype);
    H5Dclose(dset);
    H5Fclose(file);
    std::filesystem::remove_all(output_dir);
}
