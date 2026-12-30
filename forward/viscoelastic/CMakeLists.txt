# forward/viscoelastic/CMakeLists.txt — viscoelastic SEM solver executables (SLS attenuation)
#
# Produces (via add_sem_physics_solvers): sem_visco                STATIC — CPU+MPI viscoelastic
# library sem_visco_cuda_nompi     STATIC — CUDA+noop-exchange viscoelastic library sem_visco_cuda
# STATIC — CUDA+MPI viscoelastic library sem_solver_viscoelastic_mpi       CPU + MPI
# sem_solver_viscoelastic_cuda      CUDA single-GPU, no MPI sem_solver_viscoelastic_mpi_cuda  CUDA
# + MPI multi-GPU
#
# Reuses sem_shared for solver infrastructure. Only the element kernel differs from the elastic
# solver.

# Viscoelastic element sources
set(VISCO_CPU_SRCS src/element_cpu.cpp)
set(VISCO_CUDA_SRCS src/element_cuda.cu)

add_sem_physics_solvers(
    SOLVER
    viscoelastic
    LIB
    sem_visco
    CPU_ELEM_SRCS
    ${VISCO_CPU_SRCS}
    CUDA_ELEM_SRCS
    ${VISCO_CUDA_SRCS})

set(INTERFACE_DRIVER
    "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/verification/visco-interface/driver.cpp")
if(TARGET sem_visco)
    add_executable(sem_interface_cpu ${INTERFACE_DRIVER})
    target_link_libraries(sem_interface_cpu PRIVATE sem_visco)
    set_target_properties(sem_interface_cpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                       "${SEM_RUNTIME_OUTPUT_DIRECTORY}")
endif()
if(TARGET sem_visco_cuda_nompi)
    add_executable(sem_interface_cuda ${INTERFACE_DRIVER})
    target_compile_definitions(sem_interface_cuda PRIVATE SEM_NO_MPI)
    target_link_libraries(sem_interface_cuda PRIVATE sem_visco_cuda_nompi)
    set_target_properties(sem_interface_cuda PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                        "${SEM_RUNTIME_OUTPUT_DIRECTORY}")
endif()
