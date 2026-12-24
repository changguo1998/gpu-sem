#pragma once

/// @file
/// CUDA error-checking utility macro.
///
/// Wraps CUDA runtime API calls and reports file/line on failure.
/// Only active when SEM_WITH_CUDA is defined.

#include <cstdio>
#include <cstdlib>

#ifdef SEM_WITH_CUDA
#include <cuda_runtime.h>

/// Check a CUDA runtime API call and abort on error with file/line info.
#define SEM_CUDA_CHECK(call)                                                  \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d — %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err));                                 \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

#else
// Stub — no-op when CUDA is disabled
#define SEM_CUDA_CHECK(call) (void)(call)
#endif  // SEM_WITH_CUDA