# tests/CMakeLists.txt - Catch2 tests for forward solver

if(POLICY CMP0110)
    cmake_policy(SET CMP0110 NEW)
endif()

# Include Catch2 helper module (provides catch_discover_tests)
if(DEFINED catch2_SOURCE_DIR)
    list(PREPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
endif()
include(Catch)

# ---------------------------------------------------------------
# Forward solver tests (require MPI — link sem_elastic)
# ---------------------------------------------------------------

if(MPI_FOUND)
    # Build helper — creates test executable with proper includes/link
    function(add_sem_test_build name source)
        add_executable(${name} ${source})
        target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/forward/share/include
                                                   ${HDF5_INCLUDE_DIRS})
        target_link_libraries(${name} PRIVATE sem_elastic Catch2::Catch2WithMain MPI::MPI_CXX
                                              ${HDF5_C_LIBRARIES})
        target_compile_features(${name} PRIVATE cxx_std_17)
    endfunction()

    # Full test helper — build + auto-discover test cases
    function(add_sem_test name source)
        add_sem_test_build(${name} ${source})
        catch_discover_tests(${name})
    endfunction()

    # GLL quadrature tests
    add_sem_test(test_gll test_gll.cpp)

    # Element residual tests (core physics — matrix-free K·u)
    add_sem_test(test_element test_element.cpp)

    # PML damping tests
    add_sem_test(test_pml test_pml.cpp)

    # SLS attenuation tests
    add_sem_test(test_sls test_sls.cpp)

    # Finite-Q constitutive response against SPECFEM reference parameters.
    add_executable(test_sls_finite_q test_sls_finite_q.cpp)
    target_include_directories(test_sls_finite_q PRIVATE ${CMAKE_SOURCE_DIR}/forward/share/include
                                                         ${HDF5_INCLUDE_DIRS})
    target_link_libraries(test_sls_finite_q PRIVATE sem_visco Catch2::Catch2WithMain MPI::MPI_CXX
                                                    ${HDF5_C_LIBRARIES})
    target_compile_features(test_sls_finite_q PRIVATE cxx_std_17)
    catch_discover_tests(test_sls_finite_q)

    # I/O round-trip tests (HDF5)
    add_sem_test(test_io test_io.cpp)

    # Restart round-trip tests (HDF5 + C-PML state)
    add_sem_test(test_restart test_restart.cpp)

    # Record writer tests (HDF5) — unified schema across Debug and Release
    add_sem_test(test_record test_record.cpp)

    # Station recorder tests (HDF5, shard merge, resume truncation)
    add_sem_test(test_station test_station.cpp)
    # Assembly tests
    add_sem_test(test_assembly test_assembly.cpp)

    # Exchange tests (MPI, requires mpirun -np 2 for multi-rank cases)
    add_executable(test_exchange test_exchange.cpp)
    target_include_directories(test_exchange PRIVATE ${CMAKE_SOURCE_DIR}/forward/share/include
                                                     ${HDF5_INCLUDE_DIRS})
    target_link_libraries(test_exchange PRIVATE sem_elastic Catch2::Catch2 MPI::MPI_CXX
                                                ${HDF5_C_LIBRARIES})
    target_compile_features(test_exchange PRIVATE cxx_std_17)

    add_test(NAME "Exchange halo transfers data between two ranks"
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:test_exchange>
                     "Exchange halo transfers data between two ranks")
    add_test(NAME "Exchange accumulate adds received data (CG-SEM assembly)"
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:test_exchange>
                     "Exchange accumulate adds received data (CG-SEM assembly)")
    add_test(NAME "Exchange with empty patterns is no-op"
             COMMAND $<TARGET_FILE:test_exchange> "Exchange with empty patterns is no-op")

    message(STATUS "MPI-dependent forward tests enabled")
else()
    message(WARNING "MPI not found — forward solver tests disabled")
endif()

# ---------------------------------------------------------------
# CUDA element residual tests (requires CUDA toolkit, no MPI needed)
# ---------------------------------------------------------------
if(TARGET sem_elastic_cuda_nompi)
    add_executable(test_element_cuda test_element_cuda.cu)
    target_include_directories(test_element_cuda PRIVATE ${CMAKE_SOURCE_DIR}/forward/share/include
                                                         ${HDF5_INCLUDE_DIRS})
    target_link_libraries(test_element_cuda PRIVATE sem_elastic_cuda_nompi Catch2::Catch2WithMain
                                                    ${HDF5_C_LIBRARIES} CUDA::cudart)
    target_compile_features(test_element_cuda PRIVATE cxx_std_17)
    target_compile_definitions(test_element_cuda PRIVATE SEM_WITH_CUDA SEM_ACTIVE_BACKEND=1)
    target_compile_options(test_element_cuda
                           PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    set_target_properties(test_element_cuda PROPERTIES CUDA_ARCHITECTURES
                                                       "${SEM_CUDA_ARCHITECTURES}")
    catch_discover_tests(test_element_cuda)

    message(STATUS "CUDA element tests enabled")
endif()
