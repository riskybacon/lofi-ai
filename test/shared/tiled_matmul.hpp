#pragma once

#include <cstddef>

#include <lofi/shared/tiles/tiles.hpp>

/**
 * @brief c += a @ b on the CPU, one tile at a time, so that the elements that it needs stay in the cache
 */
template <typename T, size_t Size>
void tiled_matmul(T *c_data, const T *a_data, const T *b_data, const lofi::Tiles<Size, Size> &c,
                  const lofi::Tiles<Size, Size> &a, const lofi::Tiles<Size, Size> &b) {
    for (size_t row = 0; row < c.count(0); ++row) {
        for (size_t inner = 0; inner < a.count(1); ++inner) {
            for (size_t column = 0; column < c.count(1); ++column) {
                const auto c_tile = c[row, column];
                const auto a_tile = a[row, inner];
                const auto b_tile = b[inner, column];
                const size_t num_columns = c_tile.extents(1);
                a_tile.for_each([&](const size_t i, const size_t k) {
                    const T a_ik = a_data[a_tile[i, k]];
                    for (size_t j = 0; j < num_columns; ++j) {
                        c_data[c_tile[i, j]] += a_ik * b_data[b_tile[k, j]];
                    }
                });
            }
        }
    }
}
