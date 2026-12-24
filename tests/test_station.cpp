// tests/test_station.cpp — StationRecorder unit tests (merge, resume truncation, linear strain)
#include <hdf5.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <string>
#include <vector>

#include "sem/station.hpp"
#include "sem/types.hpp"

using namespace sem;

namespace {

StationOutputSettings make_two_station_settings(const std::string& precision = "float64") {
    StationOutputSettings settings;
    settings.enabled = true;
    settings.fields = {true, true, true, true};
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

}  // namespace

TEST_CASE("StationRecorder samples linear displacement and merges multi-rank shards",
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

    // Linear field u = (0.2*x, 0.3*y, -0.1*z) -> strain = (0.2, 0.3, -0.1, 0, 0, 0)
    RankData part0;
    part0.local_cell2rank_node = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<sem::Real> disp0(8 * 3, 0.0), vel0(8 * 3, 1.0), acc0(8 * 3, -2.0);
    std::vector<sem::Real> disp1(8 * 3, 0.0), vel1(8 * 3, 3.0), acc1(8 * 3, -4.0);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < 2; ++k) {
                const int n = (i * 2 + j) * 2 + k;
                disp0[n * 3 + 0] = static_cast<sem::Real>(0.2 * i);
                disp0[n * 3 + 1] = static_cast<sem::Real>(0.3 * j);
                disp0[n * 3 + 2] = static_cast<sem::Real>(-0.1 * k);
                disp1[n * 3 + 0] = static_cast<sem::Real>(0.2 * (i + 1));
                disp1[n * 3 + 1] = static_cast<sem::Real>(0.3 * j);
                disp1[n * 3 + 2] = static_cast<sem::Real>(-0.1 * k);
            }
        }
    }

    rec0.sample_cpu(0, 0.0, part0, disp0, vel0, acc0);
    rec0.sample_cpu(1, 0.01, part0, disp0, vel0, acc0);
    rec1.sample_cpu(0, 0.0, part0, disp1, vel1, acc1);
    rec1.sample_cpu(1, 0.01, part0, disp1, vel1, acc1);

    rec0.flush_shard();
    rec1.flush_shard();
    rec0.merge_shards_on_rank0();

    REQUIRE(std::filesystem::exists(out_dir + "/stations.h5"));
    REQUIRE_FALSE(std::filesystem::exists(out_dir + "/.stations_rank_0.h5"));
    REQUIRE_FALSE(std::filesystem::exists(out_dir + "/.stations_rank_1.h5"));

    hid_t fid = H5Fopen((out_dir + "/stations.h5").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(fid >= 0);

    hid_t dstrain = H5Dopen2(fid, "strain", H5P_DEFAULT);
    REQUIRE(dstrain >= 0);
    hid_t plist = H5Dget_create_plist(dstrain);
    REQUIRE(H5Pget_nfilters(plist) == 0);
    H5Pclose(plist);
    std::vector<double> strain(2 * 2 * 6, 0.0);
    REQUIRE(H5Dread(dstrain, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, strain.data()) >=
            0);
    H5Dclose(dstrain);

    REQUIRE(strain[0] == Catch::Approx(0.2).margin(1e-6));
    REQUIRE(strain[1] == Catch::Approx(0.3).margin(1e-6));
    REQUIRE(strain[2] == Catch::Approx(-0.1).margin(1e-6));
    REQUIRE(strain[6 + 0] == Catch::Approx(0.2).margin(1e-6));

    // Resume truncation keeps strictly step <= restart_step.
    H5Fclose(fid);
    StationRecorder resumed(out_dir, 0, 2, 2, 0.01, settings, {0});
    resumed.load_for_resume(0);
    REQUIRE(resumed.steps().size() == 1);
    REQUIRE(resumed.steps()[0] == 0);

    std::filesystem::remove_all(out_dir);
}
