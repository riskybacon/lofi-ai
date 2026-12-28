/**
 * @file
 * @brief Two kernels for each shape in matmul_tiles.hpp, for inputs with 32 bits and in BF16
 */
#include <lofi/cuda/kernels.cu>

#include "matmul_tiles.hpp"

#define KERNEL(BLOCK, THREADS, ROWS, COLUMNS)                                                                          \
    extern "C" __global__ void tiles_##BLOCK##_##THREADS##_##ROWS##_##COLUMNS##_float(                                 \
        MatrixView<float> out, MatrixView<const float> a, MatrixView<const float> b, unsigned group_rows) {            \
        matmul<MatmulConfig{{BLOCK, THREADS, ROWS, COLUMNS}, true}>(out, a, b, group_rows);                            \
    }                                                                                                                  \
    extern "C" __global__ void tiles_##BLOCK##_##THREADS##_##ROWS##_##COLUMNS##_bf16(                                  \
        MatrixView<float> out, MatrixView<const __nv_bfloat16> a, MatrixView<const __nv_bfloat16> b,                   \
        unsigned group_rows) {                                                                                         \
        matmul<MatmulConfig{{BLOCK, THREADS, ROWS, COLUMNS}, true}>(out, a, b, group_rows);                            \
    }
TILE_SHAPES(KERNEL)
