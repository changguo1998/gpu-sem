# forward/elastic/CMakeLists.txt — elastic SEM solver executables
#
# Produces (via add_sem_physics_solvers): sem_elastic              STATIC — CPU+MPI elastic library
# sem_elastic_cuda_nompi   STATIC — CUDA+noop-exchange elastic library sem_elastic_cuda STATIC —
# CUDA+MPI elastic library sem_solver_elastic_mpi       CPU + MPI sem_solver_elastic_cuda CUDA
# single-GPU, no MPI sem_solver_elastic_mpi_cuda  CUDA + MPI multi-GPU

# Elastic element sources
set(ELASTIC_CPU_SRCS src/element_cpu.cpp)
set(ELASTIC_CUDA_SRCS src/element_cuda.cu)

add_sem_physics_solvers(
    SOLVER
    elastic
    LIB
    sem_elastic
    CPU_ELEM_SRCS
    ${ELASTIC_CPU_SRCS}
    CUDA_ELEM_SRCS
    ${ELASTIC_CUDA_SRCS})

if(TARGET sem_elastic_cuda_nompi)
    add_executable(
        sem_elastic_packet_cuda
        "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/verification/visco-interface/driver.cpp")
    target_compile_definitions(sem_elastic_packet_cuda PRIVATE SEM_NO_MPI)
    target_link_libraries(sem_elastic_packet_cuda PRIVATE sem_elastic_cuda_nompi)
    set_target_properties(sem_elastic_packet_cuda PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                             "${SEM_RUNTIME_OUTPUT_DIRECTORY}")
endif()
