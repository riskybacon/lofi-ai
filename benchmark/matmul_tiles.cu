/**
 * @file
 * @brief Two kernels for each shape in matmul_tiles.hpp, for inputs with 32 bits and in BF16
 */
#include <lofi/cuda/matmul.cu>

#include "matmul_tiles.hpp"

#define KERNEL(ROWS, COLUMNS, THREADS, WARP_ROWS, WARP_COLUMNS)                                                        \
    extern "C" __global__ void tiles_##ROWS##_##COLUMNS##_##THREADS##_##WARP_ROWS##_##WARP_COLUMNS##_float(            \
        MatrixView<float> out, MatrixView<const float> a, MatrixView<const float> b, unsigned group_rows) {            \
        matmul<MatmulConfig{{ROWS, COLUMNS, THREADS, WARP_ROWS, WARP_COLUMNS}, true}>(out, a, b, group_rows);          \
    }                                                                                                                  \
    extern "C" __global__ void tiles_##ROWS##_##COLUMNS##_##THREADS##_##WARP_ROWS##_##WARP_COLUMNS##_bf16(             \
        MatrixView<float> out, MatrixView<const __nv_bfloat16> a, MatrixView<const __nv_bfloat16> b,                   \
        unsigned group_rows) {                                                                                         \
        matmul<MatmulConfig{{ROWS, COLUMNS, THREADS, WARP_ROWS, WARP_COLUMNS}, true}>(out, a, b, group_rows);          \
    }
TILE_SHAPES(KERNEL)
