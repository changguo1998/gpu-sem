// tests/test_assembly.cpp — CG-SEM scatter / gather tests
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <vector>

#include "sem/assembly.hpp"
#include "sem/types.hpp"

using namespace sem;
using Catch::Matchers::WithinAbs;

// ===================================================================
// CG-SEM scatter / gather tests
// ===================================================================

TEST_CASE("scatter_to_rank accumulates shared-node contributions", "[scatter]") {
    // 2 elements, each with 2 GLL nodes (n_node=2).
    // local_cell2rank_node: elem0 n0→0, n1→1; elem1 n0→1, n1→2.
    // Global: [0] = elem0[0], [1] = elem0[1]+elem1[0], [2] = elem1[1].
    const int n_local_cell = 2;
    const int n_node = 2;

    std::vector<int32_t> local_cell2rank_node = {0, 1,   // elem 0: node0→glob0, node1→glob1
                                                 1, 2};  // elem 1: node0→glob1, node1→glob2
    int n_rank_node = 3;

    // elem0: n0=[10,20,30], n1=[40,50,60]
    // elem1: n0=[100,200,300], n1=[400,500,600]
    std::vector<sem::Real> local_cell_residual = {
        10.0,  20.0,  30.0,   // elem0 node0
        40.0,  50.0,  60.0,   // elem0 node1
        100.0, 200.0, 300.0,  // elem1 node0
        400.0, 500.0, 600.0   // elem1 node1
    };

    std::vector<sem::Real> rank_node_residual(n_rank_node * 3, -1.0);
    scatter_to_rank(local_cell_residual, local_cell2rank_node, n_local_cell, n_node,
                    rank_node_residual);

    // glob0: only elem0 node0 → [10, 20, 30]
    REQUIRE_THAT(rank_node_residual[0], WithinAbs(10.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[1], WithinAbs(20.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[2], WithinAbs(30.0, 1e-12));
    // glob1: elem0 node1 + elem1 node0 → [40+100=140, 50+200=250, 60+300=360]
    REQUIRE_THAT(rank_node_residual[3], WithinAbs(140.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[4], WithinAbs(250.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[5], WithinAbs(360.0, 1e-12));
    // glob2: only elem1 node1 → [400, 500, 600]
    REQUIRE_THAT(rank_node_residual[6], WithinAbs(400.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[7], WithinAbs(500.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[8], WithinAbs(600.0, 1e-12));
}

TEST_CASE("gather_from_rank copies global values to element-local", "[gather]") {
    const int n_local_cell = 2;
    const int n_node = 2;

    std::vector<int32_t> local_cell2rank_node = {0, 1,   // elem 0: node0→glob0, node1→glob1
                                                 1, 2};  // elem 1: node0→glob1, node1→glob2

    // Global displacement: glob0=[1,2,3], glob1=[4,5,6], glob2=[7,8,9]
    std::vector<sem::Real> global_disp = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0};
    std::vector<sem::Real> elem_disp(n_local_cell * n_node * 3, -1.0);

    gather_from_rank(global_disp, local_cell2rank_node, n_local_cell, n_node, elem_disp);

    // elem0 node0 → glob0 = [1,2,3]
    REQUIRE_THAT(elem_disp[0], WithinAbs(1.0, 1e-12));
    REQUIRE_THAT(elem_disp[1], WithinAbs(2.0, 1e-12));
    REQUIRE_THAT(elem_disp[2], WithinAbs(3.0, 1e-12));
    // elem0 node1 → glob1 = [4,5,6]
    REQUIRE_THAT(elem_disp[3], WithinAbs(4.0, 1e-12));
    REQUIRE_THAT(elem_disp[4], WithinAbs(5.0, 1e-12));
    REQUIRE_THAT(elem_disp[5], WithinAbs(6.0, 1e-12));
    // elem1 node0 → glob1 = [4,5,6]
    REQUIRE_THAT(elem_disp[6], WithinAbs(4.0, 1e-12));
    REQUIRE_THAT(elem_disp[7], WithinAbs(5.0, 1e-12));
    REQUIRE_THAT(elem_disp[8], WithinAbs(6.0, 1e-12));
    // elem1 node1 → glob2 = [7,8,9]
    REQUIRE_THAT(elem_disp[9], WithinAbs(7.0, 1e-12));
    REQUIRE_THAT(elem_disp[10], WithinAbs(8.0, 1e-12));
    REQUIRE_THAT(elem_disp[11], WithinAbs(9.0, 1e-12));
}

TEST_CASE("scatter-gather round-trip with shared nodes", "[scatter][gather]") {
    // 3 elements, 1 node each. local_cell2rank_node: elem0→0, elem1→1, elem2→0 (shared).
    const int n_local_cell = 3;
    const int n_node = 1;

    std::vector<int32_t> local_cell2rank_node = {0, 1, 0};
    int n_rank_node = 2;

    // Global: glob0=[10,20,30], glob1=[40,50,60]
    std::vector<sem::Real> global_disp = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
    std::vector<sem::Real> elem_disp(n_local_cell * n_node * 3, 0.0);

    // Gather
    gather_from_rank(global_disp, local_cell2rank_node, n_local_cell, n_node, elem_disp);

    // elem0 and elem2 both have glob0 values
    REQUIRE_THAT(elem_disp[0], WithinAbs(10.0, 1e-12));  // elem0 x
    REQUIRE_THAT(elem_disp[6], WithinAbs(10.0, 1e-12));  // elem2 x

    // Set element-local to known values (like residual computation)
    for (int d = 0; d < 3; ++d) {
        elem_disp[0 + d] = 100.0 + d;  // elem0 = [100, 101, 102]
        elem_disp[3 + d] = 200.0 + d;  // elem1 = [200, 201, 202]
        elem_disp[6 + d] = 300.0 + d;  // elem2 = [300, 301, 302]
    }

    // Scatter back: glob0 = elem0 + elem2, glob1 = elem1
    std::vector<sem::Real> rank_node_residual(n_rank_node * 3, 0.0);
    scatter_to_rank(elem_disp, local_cell2rank_node, n_local_cell, n_node, rank_node_residual);

    // glob0: [100+300=400, 101+301=402, 102+302=404]
    REQUIRE_THAT(rank_node_residual[0], WithinAbs(400.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[1], WithinAbs(402.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[2], WithinAbs(404.0, 1e-12));
    // glob1: [200, 201, 202]
    REQUIRE_THAT(rank_node_residual[3], WithinAbs(200.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[4], WithinAbs(201.0, 1e-12));
    REQUIRE_THAT(rank_node_residual[5], WithinAbs(202.0, 1e-12));
}