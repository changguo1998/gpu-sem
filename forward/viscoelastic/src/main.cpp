// forward/viscoelastic/src/main.cpp
//
// gf_solver_viscoelastic_* [--config PATH] [--partitions-dir DIR] [--output-dir DIR] [--resume]
#include "gf/solver.hpp"

int main(int argc, char** argv) {
    return gf::run_cli(argc, argv, "gf_solver_viscoelastic");
}
