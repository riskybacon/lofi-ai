#pragma once

#ifdef __CUDACC__
#include <cuda/std/span>
using cuda::std::span;
#else
#include <span>
using std::span;
#endif
