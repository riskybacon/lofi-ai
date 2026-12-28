/**
 * @file
 * @brief One kernel for each shape in matmul_tiles.hpp
 */
#include <lofi/cuda/kernels.cu>

#include "matmul_tiles.hpp"

#define KERNEL(BLOCK, THREADS, ROWS, COLUMNS)                                                                          \
    extern "C" __global__ void tiles_##BLOCK##_##THREADS##_##ROWS##_##COLUMNS(                                         \
        MatrixView<float> out, MatrixView<const float> a, MatrixView<const float> b) {                                 \
        matmul<MatmulTiles{BLOCK, THREADS, ROWS, COLUMNS}, true>(out, a, b);                                           \
    }
TILE_SHAPES(KERNEL)
