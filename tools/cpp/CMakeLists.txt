# tools/cpp/CMakeLists.txt — C++ VTK conversion tools Built with OpenMP multithreading. Requires
# HDF5 C library. Keep Python editions in tools/*.py — these are accelerated alternatives.

cmake_minimum_required(VERSION 3.16)
project(sem_vtk_tools LANGUAGES CXX)

find_package(HDF5 REQUIRED COMPONENTS C)
find_package(OpenMP QUIET)
include(GNUInstallDirs)
if(NOT DEFINED SEM_RUNTIME_OUTPUT_DIRECTORY)
    set(SEM_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
endif()

# Common include
set(TOOLS_CPP_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# ── model2vtk ──────
add_executable(sem_model2vtk model2vtk.cpp)
target_include_directories(sem_model2vtk PRIVATE ${TOOLS_CPP_DIR} ${HDF5_INCLUDE_DIRS})
target_link_libraries(sem_model2vtk PRIVATE ${HDF5_C_LIBRARIES})

# ── partition2vtk ──
add_executable(sem_partition2vtk partition2vtk.cpp)
target_include_directories(sem_partition2vtk PRIVATE ${TOOLS_CPP_DIR} ${HDF5_INCLUDE_DIRS})
target_link_libraries(sem_partition2vtk PRIVATE ${HDF5_C_LIBRARIES})

# ── wavefield2vtk ──
add_executable(sem_wavefield2vtk wavefield2vtk.cpp)
target_include_directories(sem_wavefield2vtk PRIVATE ${TOOLS_CPP_DIR} ${HDF5_INCLUDE_DIRS})
target_link_libraries(sem_wavefield2vtk PRIVATE ${HDF5_C_LIBRARIES})

# ── wavefield2vtk_detail ──
add_executable(sem_wavefield2vtk_detail wavefield2vtk_detail.cpp)
target_include_directories(sem_wavefield2vtk_detail PRIVATE ${TOOLS_CPP_DIR} ${HDF5_INCLUDE_DIRS})
target_link_libraries(sem_wavefield2vtk_detail PRIVATE ${HDF5_C_LIBRARIES})

# ── OpenMP ──
if(OpenMP_CXX_FOUND)
    foreach(tgt sem_model2vtk sem_partition2vtk sem_wavefield2vtk sem_wavefield2vtk_detail)
        target_link_libraries(${tgt} PRIVATE OpenMP::OpenMP_CXX)
        target_compile_options(${tgt} PRIVATE ${OpenMP_CXX_FLAGS})
    endforeach()
    message(STATUS "OpenMP found: parallel VTK tools enabled")
else()
    message(STATUS "OpenMP not found: single-threaded VTK tools")
endif()

foreach(tgt sem_model2vtk sem_partition2vtk sem_wavefield2vtk sem_wavefield2vtk_detail)
    target_compile_features(${tgt} PRIVATE cxx_std_17)
    set_target_properties(${tgt} PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                            "${SEM_RUNTIME_OUTPUT_DIRECTORY}")
endforeach()

install(TARGETS sem_model2vtk sem_partition2vtk sem_wavefield2vtk sem_wavefield2vtk_detail
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT sem_tools)
