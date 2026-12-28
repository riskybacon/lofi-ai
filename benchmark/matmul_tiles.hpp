#pragma once

/**
 * @brief The tiles that matmul_tiles.cpp compares, with the numbers of a MatmulTiles
 *
 * To try others, add them here.
 */
#define TILE_SHAPES(SHAPE)                                                                                             \
    SHAPE(64, 256, 32, 16)                                                                                             \
    SHAPE(64, 128, 32, 32)                                                                                             \
    SHAPE(64, 64, 64, 32)                                                                                              \
    SHAPE(128, 512, 32, 32)                                                                                            \
    SHAPE(128, 256, 64, 32)                                                                                            \
    SHAPE(128, 128, 64, 64)
