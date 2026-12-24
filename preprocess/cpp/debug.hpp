#pragma once

#include <cstdio>

#if defined(SEM_ENABLE_DIAGNOSTICS) || defined(DEBUG)
#define SEM_PREPROCESS_DEBUG_LOG(...) fprintf(stderr, __VA_ARGS__)
#else
#define SEM_PREPROCESS_DEBUG_LOG(...) ((void)0)
#endif
