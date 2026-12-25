// tests/test_record.cpp — configurable RecordWriter tests (nodal continuous + element-local)
#include <hdf5.h>

#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <string>
#include <vector>

#include "sem/record.hpp"

using namespace sem;

TEST_CASE("RecordWriter writes deduplicated nodal map and all 8 field layouts", "[record]") {
    const std::string output_dir = "test_record_output_subset";
    std::filesystem::remove_all(output_dir);

    constexpr int ngll = 2;
    constexpr int n_node = ngll * ngll * ngll;
    std::vector<int32_t> output_cells = {2, 0};
    std::vector<int64_t> global_ids = {12, 10};
    // Two cells sharing 4 corner nodes => 12 deduplicated output nodes instead of 16.
    constexpr int n_output_node = 12;
    std::vector<int32_t> output_node_rank = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    std::vector<int64_t> output_node_global_ids = {100, 101, 102, 103, 104, 105,
                                                   106, 107, 108, 109, 110, 111};
    std::vector<int32_t> cell2output_node = {
        0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11,
    };

    WavefieldOutputSettings settings;
    settings.enabled = true;
    settings.fields.displacement = true;
    settings.fields.strain = true;
    settings.fields.stress = true;
    settings.fields.rotation = true;
    settings.fields.divergence = true;
    settings.fields.pressure = true;
    settings.dt_s = 0.01;
    settings.stride = 2;
    settings.precision = "float64";
    settings.include_pml = false;

    RecordWriter writer(output_dir, 3, output_cells, global_ids, output_node_rank,
                        output_node_global_ids, cell2output_node, 4, 20, ngll, settings, 3, 1);
    writer.write_map();

    std::vector<sem::Real> disp(n_output_node * 3, 1.5);
    std::vector<sem::Real> strain(output_cells.size() * n_node * 6, -0.25);
    std::vector<sem::Real> stress(output_cells.size() * n_node * 6, 10.0);
    std::vector<sem::Real> rotation(output_cells.size() * n_node * 3, 0.125);
    std::vector<sem::Real> divergence(output_cells.size() * n_node, 0.5);
    std::vector<sem::Real> pressure(output_cells.size() * n_node, -3.5);
    WavefieldStepData step_data;
    step_data.displacement = disp.data();
    step_data.strain = strain.data();
    step_data.stress = stress.data();
    step_data.rotation = rotation.data();
    step_data.divergence = divergence.data();
    step_data.pressure = pressure.data();
    writer.write_step(4, 0.04, step_data);

    const std::string map_path = output_dir + "/wavefield_map_3.h5";
    const std::string rec_path = output_dir + "/record_3_4.h5";
    REQUIRE(std::filesystem::exists(map_path));
    REQUIRE(std::filesystem::exists(rec_path));

    hid_t map_file = H5Fopen(map_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(map_file >= 0);
    REQUIRE(H5Lexists(map_file, "output_cell_local", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(map_file, "output_cell_global_ids", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(map_file, "output_node_rank", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(map_file, "output_node_global_ids", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(map_file, "output_cell2output_node", H5P_DEFAULT) > 0);
    hid_t c2n = H5Dopen2(map_file, "output_cell2output_node", H5P_DEFAULT);
    hid_t c2n_space = H5Dget_space(c2n);
    hsize_t c2n_dims[2] = {};
    REQUIRE(H5Sget_simple_extent_ndims(c2n_space) == 2);
    H5Sget_simple_extent_dims(c2n_space, c2n_dims, nullptr);
    REQUIRE(c2n_dims[0] == output_cells.size());
    REQUIRE(c2n_dims[1] == n_node);
    H5Sclose(c2n_space);
    H5Dclose(c2n);
    H5Fclose(map_file);

    hid_t rec_file = H5Fopen(rec_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(rec_file >= 0);
    REQUIRE(H5Lexists(rec_file, "displacement", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "strain", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "stress", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "rotation", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "divergence", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "pressure", H5P_DEFAULT) > 0);
    REQUIRE(H5Lexists(rec_file, "velocity", H5P_DEFAULT) == 0);
    REQUIRE(H5Lexists(rec_file, "acceleration", H5P_DEFAULT) == 0);

    // Continuous nodal displacement is 3D: [1, n_output_node, 3]
    {
        hid_t dset = H5Dopen2(rec_file, "displacement", H5P_DEFAULT);
        REQUIRE(dset >= 0);
        hid_t plist = H5Dget_create_plist(dset);
        REQUIRE(H5Pget_nfilters(plist) == 0);
        hid_t dtype = H5Dget_type(dset);
        REQUIRE(H5Tget_size(dtype) == sizeof(double));
        hid_t space = H5Dget_space(dset);
        hsize_t dims[3] = {};
        REQUIRE(H5Sget_simple_extent_ndims(space) == 3);
        H5Sget_simple_extent_dims(space, dims, nullptr);
        REQUIRE(dims[0] == 1);
        REQUIRE(dims[1] == n_output_node);
        REQUIRE(dims[2] == 3);
        H5Sclose(space);
        H5Tclose(dtype);
        H5Pclose(plist);
        H5Dclose(dset);
    }

    // Element-local fields are 4D: [1, n_output_cell, n_node, ncomp]
    const std::pair<const char*, hsize_t> elem_fields[] = {
        {"strain", 6}, {"stress", 6}, {"rotation", 3}, {"divergence", 1}, {"pressure", 1},
    };
    for (const auto& [name, ncomp] : elem_fields) {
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
        REQUIRE(dims[3] == ncomp);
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
    settings.fields.velocity = true;
    settings.dt_s = 0.01;
    settings.stride = 1;
    settings.precision = "float32";
    settings.include_pml = true;

    RecordWriter empty_writer(output_dir, 0, {}, {}, {}, {}, {}, 2, 12, ngll, settings, 0, 1);
    empty_writer.write_map();
    empty_writer.write_step(0, 0.0, WavefieldStepData{});
    REQUIRE(std::filesystem::exists(output_dir + "/wavefield_map_0.h5"));
    REQUIRE_FALSE(std::filesystem::exists(output_dir + "/record_0_0.h5"));

    std::vector<int32_t> node_rank = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int64_t> node_gids = {10, 11, 12, 13, 14, 15, 16, 17};
    RecordWriter writer(output_dir, 1, {0}, {5}, node_rank, node_gids, node_rank, 1, n_node, ngll,
                        settings, 1, 1);
    writer.write_map();
    std::vector<sem::Real> vel(n_node * 3, 2.0);
    WavefieldStepData step_data;
    step_data.velocity = vel.data();
    writer.write_step(2, 0.02, step_data);

    const std::string rec_path = output_dir + "/record_1_2.h5";
    REQUIRE(std::filesystem::exists(rec_path));
    hid_t file = H5Fopen(rec_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    hid_t dset = H5Dopen2(file, "velocity", H5P_DEFAULT);
    REQUIRE(dset >= 0);
    hid_t dtype = H5Dget_type(dset);
    REQUIRE(H5Tget_size(dtype) == sizeof(float));
    hid_t space = H5Dget_space(dset);
    hsize_t dims[3] = {};
    REQUIRE(H5Sget_simple_extent_ndims(space) == 3);
    H5Sget_simple_extent_dims(space, dims, nullptr);
    REQUIRE(dims[0] == 1);
    REQUIRE(dims[1] == n_node);
    REQUIRE(dims[2] == 3);
    H5Sclose(space);
    H5Tclose(dtype);
    H5Dclose(dset);
    H5Fclose(file);
    std::filesystem::remove_all(output_dir);
}
