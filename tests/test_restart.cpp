#include <hdf5.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "sem/restart.hpp"
#include "sem/types.hpp"

using namespace sem;

TEST_CASE("Restart round-trip preserves C-PML state", "[restart][cpml]") {
    const std::filesystem::path output_dir = "test_restart_cpml_output";
    std::filesystem::remove_all(output_dir);
    std::filesystem::create_directory(output_dir);

    std::vector<sem::Real> displacement = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::vector<sem::Real> velocity = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    std::vector<sem::Real> acceleration = {-1.0, -2.0, -3.0, -4.0, -5.0, -6.0};
    std::vector<sem::Real> damping = {0.01, 0.02};

    RankData part;
    part.has_cpml = true;
    part.pml_displ_old = {1.1, 1.2, 1.3};
    part.pml_displ_new = {2.1, 2.2, 2.3};
    part.rmemory_displ = {3.1, 3.2, 3.3, 3.4};
    part.rmemory_strain = {4.1, 4.2, 4.3, 4.4, 4.5};

    {
        RestartWriter writer(output_dir.string(), 0, 1, 2, true, 2);
        writer.write(20, 0.2, displacement, velocity, acceleration, damping, &part);
        writer.close();
    }

    RestartState state = read_restart(output_dir.string(), 0);
    REQUIRE(state.step == 20);
    REQUIRE(state.time_s == Catch::Approx(0.2));
    REQUIRE(state.has_cpml);
    REQUIRE(state.pml_displ_old == part.pml_displ_old);
    REQUIRE(state.pml_displ_new == part.pml_displ_new);
    REQUIRE(state.rmemory_displ == part.rmemory_displ);
    REQUIRE(state.rmemory_strain == part.rmemory_strain);

    const std::filesystem::path restart_path = output_dir / "restart_0.h5";
    hid_t file = H5Fopen(restart_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    REQUIRE(H5Ldelete(file, "rmemory_strain", H5P_DEFAULT) >= 0);
    H5Fclose(file);
    REQUIRE_THROWS_AS(read_restart(output_dir.string(), 0), std::runtime_error);

    std::filesystem::remove_all(output_dir);
}

TEST_CASE("Restart round-trip preserves SLS attenuation state", "[restart][sls]") {
    const std::filesystem::path output_dir = "test_restart_sls_output";
    std::filesystem::remove_all(output_dir);
    std::filesystem::create_directory(output_dir);

    std::vector<sem::Real> displacement = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::vector<sem::Real> velocity = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    std::vector<sem::Real> acceleration = {-1.0, -2.0, -3.0, -4.0, -5.0, -6.0};
    std::vector<sem::Real> damping = {0.01, 0.02};

    RankData part;
    part.has_attenuation = true;
    part.rmemory_sls = {1.25, -2.5, 3.75, 4.0, 5.5, -6.25};
    part.strain_old = {0.01, -0.02, 0.03, 0.04, -0.05, 0.06};

    {
        RestartWriter writer(output_dir.string(), 0, 1, 2, true, 2);
        writer.write(15, 0.375, displacement, velocity, acceleration, damping, &part);
        writer.close();
    }

    RestartState state = read_restart(output_dir.string(), 0);
    REQUIRE(state.step == 15);
    REQUIRE(state.time_s == Catch::Approx(0.375));
    REQUIRE(state.has_attenuation);
    REQUIRE(state.rmemory_sls == part.rmemory_sls);
    REQUIRE(state.sls_strain_old == part.strain_old);

    const std::filesystem::path restart_path = output_dir / "restart_0.h5";
    hid_t file = H5Fopen(restart_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    REQUIRE(H5Ldelete(file, "sls_strain_old", H5P_DEFAULT) >= 0);
    H5Fclose(file);
    REQUIRE_THROWS_AS(read_restart(output_dir.string(), 0), std::runtime_error);

    std::filesystem::remove_all(output_dir);
}
