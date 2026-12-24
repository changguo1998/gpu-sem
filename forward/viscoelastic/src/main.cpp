// forward/viscoelastic/src/main.cpp
//
// gf_solver_viscoelastic --direction {x,y,z} [--resume]
#include "gf/solver.hpp"

int main(int argc, char** argv) {
    return gf::run_cli(argc, argv, "gf_solver_viscoelastic");
}
