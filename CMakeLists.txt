cmake_minimum_required(VERSION 3.18)
project(gpu_sem LANGUAGES CXX)
include(GNUInstallDirs)

# Single build-time switch for debug output layout/directory shortcut.
option(DEBUG "Build diagnostic record, profiling, verbose logging, and tests" OFF)
# Independent switch for verbose debug logging and runtime profiling.
option(SEM_ENABLE_DIAGNOSTICS "Enable verbose debug logging and runtime profiling" ${DEBUG})
# Precision selection for forward solvers: FP32 (OFF, default) or FP64 (ON).
option(SEM_DOUBLE_PRECISION "Use FP64 instead of FP32 in forward solvers" OFF)

set(_sem_dir_suffix "")
if(DEBUG)
    set(_sem_dir_suffix "${_sem_dir_suffix}-debug")
endif()
if(SEM_DOUBLE_PRECISION)
    set(_sem_dir_suffix "${_sem_dir_suffix}-fp64")
endif()
if(NOT DEFINED SEM_RUNTIME_OUTPUT_DIRECTORY)
    set(SEM_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin${_sem_dir_suffix}")
endif()

if(SEM_DOUBLE_PRECISION)
    set(_sem_precision_label "FP64")
else()
    set(_sem_precision_label "FP32")
endif()

if(DEBUG)
    add_compile_definitions(DEBUG=1)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE
            Debug
            CACHE STRING "CMake build type" FORCE)
    endif()
    message(
        STATUS
            "DEBUG build (${_sem_precision_label}): diagnostics and tests enabled -> ${SEM_RUNTIME_OUTPUT_DIRECTORY}"
    )
else()
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE
            Release
            CACHE STRING "CMake build type" FORCE)
    endif()
    message(
        STATUS
            "Release build (${_sem_precision_label}): optimized solver targets -> ${SEM_RUNTIME_OUTPUT_DIRECTORY}"
    )
endif()

if(SEM_ENABLE_DIAGNOSTICS)
    add_compile_definitions(SEM_ENABLE_DIAGNOSTICS=1)
endif()

# Independent switch for building C++/CUDA unit tests.
option(BUILD_TESTING "Build C++/CUDA unit tests" ${DEBUG})

# Device backend selection: AUTO, CPU, or CUDA.
set(SEM_DEVICE_BACKEND
    "AUTO"
    CACHE STRING "Device backend: AUTO, CPU, or CUDA")
string(TOUPPER "${SEM_DEVICE_BACKEND}" SEM_DEVICE_BACKEND)
if(NOT SEM_DEVICE_BACKEND MATCHES "^(AUTO|CPU|CUDA)$")
    message(
        FATAL_ERROR
            "Invalid SEM_DEVICE_BACKEND='${SEM_DEVICE_BACKEND}' (expected AUTO, CPU, or CUDA)")
endif()

# Configurable CUDA SM architectures.
set(SEM_CUDA_ARCHITECTURES
    "80;86;87;90"
    CACHE STRING "CUDA SM architectures")

# -----------------------------------------------------------------------
# Dependencies (auto-detected where available)
# -----------------------------------------------------------------------

# MPI: optional at top level. Required for MPI-based solvers. Without MPI, only
# sem_solver_elastic_cuda (single-GPU) can be built.
find_package(MPI)
if(MPI_FOUND)
    message(STATUS "MPI found — MPI solver targets enabled")
else()
    message(WARNING "MPI not found — MPI solver targets will NOT be built")
endif()

# CUDA: controlled by SEM_DEVICE_BACKEND. Must be checked at top level because
# enable_language(CUDA) needs to happen before any CUDA targets are defined in subdirectories.
if(SEM_DEVICE_BACKEND STREQUAL "CPU")
    set(CUDAToolkit_FOUND FALSE)
    message(STATUS "CUDA disabled by SEM_DEVICE_BACKEND=CPU")
elseif(SEM_DEVICE_BACKEND STREQUAL "CUDA")
    find_package(CUDAToolkit REQUIRED)
    enable_language(CUDA)
    message(STATUS "CUDA toolkit found — CUDA solver targets enabled (SEM_DEVICE_BACKEND=CUDA)")
else()
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        message(STATUS "CUDA toolkit found — CUDA solver targets enabled")
    else()
        message(STATUS "CUDA toolkit not found — only CPU solver targets will be built")
    endif()
endif()

# Required dependencies
find_package(HDF5 REQUIRED COMPONENTS C)

# -----------------------------------------------------------------------
# Enable testing when BUILD_TESTING is ON
# -----------------------------------------------------------------------
if(BUILD_TESTING)
    include(CTest)
    find_package(Catch2 3 QUIET)
    if(NOT Catch2_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            Catch2
            GIT_REPOSITORY https://github.com/catchorg/Catch2.git
            GIT_TAG v3.5.4)
        FetchContent_MakeAvailable(Catch2)
    endif()
endif()

# -----------------------------------------------------------------------
# Subdirectories
# -----------------------------------------------------------------------
add_subdirectory(forward)
add_subdirectory(tools/cpp)
add_subdirectory(preprocess/cpp)

if(BUILD_TESTING)
    add_subdirectory(tests)

    # Alias target for convenience
    set(_sem_test_all_deps)
    if(MPI_FOUND)
        list(
            APPEND
            _sem_test_all_deps
            test_gll
            test_element
            test_pml
            test_sls
            test_sls_finite_q
            test_io
            test_record
            test_station
            test_restart
            test_assembly
            test_exchange)
    endif()
    if(TARGET test_element_cuda)
        list(APPEND _sem_test_all_deps test_element_cuda)
    endif()

    add_custom_target(
        test_all
        COMMAND ctest --output-on-failure -V
        DEPENDS ${_sem_test_all_deps})
endif()

# -----------------------------------------------------------------------
# Install scripts (convenience wrappers)
# -----------------------------------------------------------------------
install(
    PROGRAMS ${CMAKE_SOURCE_DIR}/scripts/solver.sh ${CMAKE_SOURCE_DIR}/scripts/build.sh
             ${CMAKE_SOURCE_DIR}/scripts/env.sh ${CMAKE_SOURCE_DIR}/scripts/with_mem_limit.sh
    DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT sem_scripts)

# -----------------------------------------------------------------------
# CPack (packaging support)
# -----------------------------------------------------------------------
set(CPACK_PACKAGE_NAME "gpu-sem")
set(CPACK_PACKAGE_VERSION "1.0.0")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "3D elastic and viscoelastic CG-SEM forward solver")
set(CPACK_PACKAGE_VENDOR "gpu-sem")
set(CPACK_GENERATOR "TGZ;DEB;RPM")
include(CPack)
