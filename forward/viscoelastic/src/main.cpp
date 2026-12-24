// forward/viscoelastic/src/main.cpp
//
// sem_solver_viscoelastic_* [--config PATH] [--partitions-dir DIR] [--output-dir DIR] [--resume]
#include "sem/solver.hpp"

int main(int argc, char** argv) {
    return sem::run_cli(argc, argv, "sem_solver_viscoelastic");
}
