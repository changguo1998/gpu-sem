# forward/share/CMakeLists.txt — shared solver infrastructure (physics-agnostic)
#
# Produces: sem_shared (STATIC -> libsem_shared.a)
#
# Core solver components that do NOT depend on MPI/CUDA compile-time flags. Flags-dependent sources
# (solver.cpp, exchange.cpp, cuda_step.cu) and solver-specific sources (element residual) are
# compiled per-target in each solver's CMakeLists.txt.

set(SHARED_SRCS
    src/assembly.cpp
    src/pml.cpp
    src/io.cpp
    src/record.cpp
    src/station.cpp
    src/restart.cpp
    src/attenuation.cpp)

add_library(sem_shared STATIC ${SHARED_SRCS})
option(SEM_DOUBLE_PRECISION "Use FP64 instead of FP32 in forward solvers" OFF)
if(SEM_DOUBLE_PRECISION)
    target_compile_definitions(sem_shared PUBLIC SEM_DOUBLE_PRECISION)
endif()

target_include_directories(sem_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                             ${HDF5_INCLUDE_DIRS})

target_compile_features(sem_shared PUBLIC cxx_std_17)
target_link_libraries(sem_shared PUBLIC ${HDF5_C_LIBRARIES})
