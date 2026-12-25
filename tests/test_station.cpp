// tests/test_station.cpp — StationRecorder unit tests (all 8 fields, SLS, merge, resume)
#include <hdf5.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <string>
#include <vector>

#include "sem/attenuation.hpp"
#include "sem/station.hpp"
#include "sem/types.hpp"

using namespace sem;

namespace {

StationOutputSettings make_two_station_settings(const std::string& precision = "float64") {
    StationOutputSettings settings;
    settings.enabled = true;
    settings.fields.displacement = true;
    settings.fields.velocity = true;
    settings.fields.acceleration = true;
    settings.fields.strain = true;
    settings.fields.stress = true;
    settings.fields.rotation = true;
    settings.fields.divergence = true;
    settings.fields.pressure = true;
    settings.dt_s = 0.01;
    settings.stride = 1;
    settings.precision = precision;
    settings.n_stations = 2;
    settings.n_strain_entries = 2;
    settings.names = {"STA0", "STA1"};
    settings.coords = {0.5, 0.5, 0.5, 1.5, 0.5, 0.5};
    settings.canonical_cell_ids = {0, 1};
    // 2 stations, ngll=2 => 8 nodes each; uniform average weight = 1/8
    settings.canonical_weights.assign(2 * 8, static_cast<sem::Real>(0.125));
    settings.strain_station_index = {0, 1};
    settings.strain_cell_ids = {0, 1};
    settings.strain_weights.assign(2 * 8, static_cast<sem::Real>(0.125));
    settings.strain_cell_centroids = {0.5, 0.5, 0.5, 1.5, 0.5, 0.5};
    settings.strain_vp_m_s = {3000.0, 5000.0};
    settings.strain_vs_m_s = {1500.0, 3000.0};
    settings.strain_density_kg_m3 = {2200.0, 2700.0};
    // Trilinear gradient at element center of unit cube [0,1]^3:
    // dphi/dx = +-0.25, dphi/dy = +-0.25, dphi/dz = +-0.25 in (i,j,k) order.
    settings.strain_grad_weights.resize(2 * 8 * 3, 0.0);
    for (int e = 0; e < 2; ++e) {
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                for (int k = 0; k < 2; ++k) {
                    const int n = (i * 2 + j) * 2 + k;
                    const size_t off = (static_cast<size_t>(e) * 8 + n) * 3;
                    settings.strain_grad_weights[off + 0] =
                        static_cast<sem::Real>(i == 0 ? -0.25 : 0.25);
                    settings.strain_grad_weights[off + 1] =
                        static_cast<sem::Real>(j == 0 ? -0.25 : 0.25);
                    settings.strain_grad_weights[off + 2] =
                        static_cast<sem::Real>(k == 0 ? -0.25 : 0.25);
                }
            }
        }
    }
    return settings;
}

std::vector<double> read_3d_double(hid_t fid, const char* name) {
    hid_t dset = H5Dopen2(fid, name, H5P_DEFAULT);
    REQUIRE(dset >= 0);
    hid_t plist = H5Dget_create_plist(dset);
    REQUIRE(H5Pget_nfilters(plist) == 0);
    H5Pclose(plist);
    hid_t space = H5Dget_space(dset);
    hsize_t dims[3] = {};
    REQUIRE(H5Sget_simple_extent_ndims(space) == 3);
    H5Sget_simple_extent_dims(space, dims, nullptr);
    H5Sclose(space);
    std::vector<double> data(static_cast<size_t>(dims[0] * dims[1] * dims[2]), 0.0);
    REQUIRE(H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()) >= 0);
    H5Dclose(dset);
    return data;
}

}  // namespace

TEST_CASE("StationRecorder samples all 8 fields including SLS stress and merges shards",
          "[station]") {
    const std::string out_dir = "test_station_merge_output";
    std::filesystem::remove_all(out_dir);

    auto settings = make_two_station_settings("float64");
    StationRecorder rec0(out_dir, 0, 2, 2, 0.01, settings, {0});
    StationRecorder rec1(out_dir, 1, 2, 2, 0.01, settings, {1});

    REQUIRE(rec0.local_continuous_count() == 1);
    REQUIRE(rec0.local_strain_count() == 1);
    REQUIRE(rec1.local_continuous_count() == 1);
    REQUIRE(rec1.local_strain_count() == 1);

    // Linear field with nonzero curl:
    //   u = (0.2*x - 0.4*y, 0.6*x + 0.3*y, -0.1*z)
    //   G = [[0.2, -0.4, 0], [0.6, 0.3, 0], [0, 0, -0.1]]
    //   strain = (0.2, 0.3, -0.1, 0.1, 0.0, 0.0)
    //   divergence = 0.4
    //   rotation = (0.0, 0.0, 0.5)
    RankData part0;
    part0.local_cell2rank_node = {0, 1, 2, 3, 4, 5, 6, 7};
    part0.lambda_.assign(8, static_cast<sem::Real>(100.0));
    part0.mu_.assign(8, static_cast<sem::Real>(50.0));

    // Rank 1 tests viscoelastic SLS memory subtraction:
    //   elastic stress = (100*0.4 + 2*50*0.2, 100*0.4 + 2*50*0.3, 100*0.4 + 2*50*(-0.1), 10, 0, 0)
    //                  = (60, 70, 30, 10, 0, 0)
    //   memory_sum = (dev_xx=2, dev_yy=3, trace=4, xy=5, xz=0, yz=0)
    //   visco stress = (60 - 6, 70 - 7, 30 + 5 - 4, 10 - 5, 0, 0) = (54, 63, 31, 5, 0, 0)
    //   visco pressure = -(54 + 63 + 31) / 3 = -148 / 3
    RankData part1 = part0;
    part1.has_attenuation = true;
    part1.rmemory_sls.assign(8 * SLS::MEMORY_PER_NODE, 0.0);
    for (size_t node = 0; node < 8; ++node) {
        part1.rmemory_sls[SLS::sls_memory_offset(node, 0, SLS::DEVIATORIC_XX)] = 2.0;
        part1.rmemory_sls[SLS::sls_memory_offset(node, 1, SLS::DEVIATORIC_YY)] = 3.0;
        part1.rmemory_sls[SLS::sls_memory_offset(node, 2, SLS::TRACE)] = 4.0;
        part1.rmemory_sls[SLS::sls_memory_offset(node, 0, SLS::XY)] = 5.0;
    }

    std::vector<sem::Real> disp0(8 * 3, 0.0), vel0(8 * 3, 1.0), acc0(8 * 3, -2.0);
    std::vector<sem::Real> disp1(8 * 3, 0.0), vel1(8 * 3, 3.0), acc1(8 * 3, -4.0);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < 2; ++k) {
                const int n = (i * 2 + j) * 2 + k;
                disp0[n * 3 + 0] = static_cast<sem::Real>(0.2 * i - 0.4 * j);
                disp0[n * 3 + 1] = static_cast<sem::Real>(0.6 * i + 0.3 * j);
                disp0[n * 3 + 2] = static_cast<sem::Real>(-0.1 * k);
                disp1[n * 3 + 0] = static_cast<sem::Real>(0.2 * (i + 1) - 0.4 * j);
                disp1[n * 3 + 1] = static_cast<sem::Real>(0.6 * (i + 1) + 0.3 * j);
                disp1[n * 3 + 2] = static_cast<sem::Real>(-0.1 * k);
            }
        }
    }

    rec0.sample_cpu(0, 0.0, part0, disp0, vel0, acc0);
    rec0.sample_cpu(1, 0.01, part0, disp0, vel0, acc0);
    rec1.sample_cpu(0, 0.0, part1, disp1, vel1, acc1);
    rec1.sample_cpu(1, 0.01, part1, disp1, vel1, acc1);

    rec0.flush_shard();
    rec1.flush_shard();
    rec0.merge_shards_on_rank0();

    REQUIRE(std::filesystem::exists(out_dir + "/stations.h5"));
    REQUIRE_FALSE(std::filesystem::exists(out_dir + "/.stations_rank_0.h5"));
    REQUIRE_FALSE(std::filesystem::exists(out_dir + "/.stations_rank_1.h5"));

    hid_t fid = H5Fopen((out_dir + "/stations.h5").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(fid >= 0);

    auto strain = read_3d_double(fid, "strain");
    REQUIRE(strain[0] == Catch::Approx(0.2).margin(1e-5));
    REQUIRE(strain[1] == Catch::Approx(0.3).margin(1e-5));
    REQUIRE(strain[2] == Catch::Approx(-0.1).margin(1e-5));
    REQUIRE(strain[3] == Catch::Approx(0.1).margin(1e-5));

    auto divergence = read_3d_double(fid, "divergence");
    REQUIRE(divergence[0] == Catch::Approx(0.4).margin(1e-5));
    REQUIRE(divergence[1] == Catch::Approx(0.4).margin(1e-5));

    auto rotation = read_3d_double(fid, "rotation");
    REQUIRE(rotation[0] == Catch::Approx(0.0).margin(1e-5));
    REQUIRE(rotation[1] == Catch::Approx(0.0).margin(1e-5));
    REQUIRE(rotation[2] == Catch::Approx(0.5).margin(1e-5));
    REQUIRE(rotation[3 + 2] == Catch::Approx(0.5).margin(1e-5));

    // Entry 0 (elastic): stress = (60, 70, 30, 10, 0, 0), pressure = -160/3
    // Entry 1 (SLS):     stress = (54, 63, 31, 5, 0, 0),  pressure = -148/3
    auto stress = read_3d_double(fid, "stress");
    REQUIRE(stress[0] == Catch::Approx(60.0).margin(1e-3));
    REQUIRE(stress[1] == Catch::Approx(70.0).margin(1e-3));
    REQUIRE(stress[2] == Catch::Approx(30.0).margin(1e-3));
    REQUIRE(stress[3] == Catch::Approx(10.0).margin(1e-3));
    REQUIRE(stress[6 + 0] == Catch::Approx(54.0).margin(1e-3));
    REQUIRE(stress[6 + 1] == Catch::Approx(63.0).margin(1e-3));
    REQUIRE(stress[6 + 2] == Catch::Approx(31.0).margin(1e-3));
    REQUIRE(stress[6 + 3] == Catch::Approx(5.0).margin(1e-3));

    auto pressure = read_3d_double(fid, "pressure");
    REQUIRE(pressure[0] == Catch::Approx(-160.0 / 3.0).margin(1e-3));
    REQUIRE(pressure[1] == Catch::Approx(-148.0 / 3.0).margin(1e-3));

    // Resume truncation keeps strictly step <= restart_step.
    H5Fclose(fid);
    StationRecorder resumed(out_dir, 0, 2, 2, 0.01, settings, {0});
    resumed.load_for_resume(0);
    REQUIRE(resumed.steps().size() == 1);
    REQUIRE(resumed.steps()[0] == 0);

    std::filesystem::remove_all(out_dir);
}
