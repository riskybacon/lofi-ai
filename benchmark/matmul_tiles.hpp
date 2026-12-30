#pragma once

/**
 * @brief The tiles that matmul_tiles.cpp compares, with the numbers of a MatmulTiles
 *
 * To try others, add them here. With 128 x 128 results, 512 threads need more shared memory for BF16 than a block can
 * have.
 */
#define TILE_SHAPES(SHAPE)                                                                                             \
    SHAPE(64, 64, 256, 32, 16)                                                                                         \
    SHAPE(64, 64, 128, 32, 32)                                                                                         \
    SHAPE(64, 64, 64, 64, 32)                                                                                          \
    SHAPE(128, 128, 256, 64, 32)                                                                                       \
    SHAPE(128, 128, 128, 64, 64)
