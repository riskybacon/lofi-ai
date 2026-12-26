#pragma once
#include <array>
#include <cstddef>
#include <sstream>
#include <stdexcept>

#include <lofi/layout.hpp>

/**
 * @brief Walk through several layouts with the same extents at the same time, one row at a time
 *
 * This visits the elements in the same order as the iterators of the layouts, but leaves the loop
 * over a row to func, where the compiler can optimize it. Dimensions that are next to each other in
 * all layouts are joined, so the rows are as long as possible. Tensors without gaps are one row.
 *
 * @param func Called as func(offsets, strides, n). Element i of the row has the index
 *             offsets[k] + i * strides[k] in layout k, and the row has n elements.
 */
template <size_t N, typename Func> void for_each_row(const std::array<Layout, N> &layouts, Func func) {
    const extent_type &extents = layouts[0].extents();
    for (const auto &layout : layouts) {
        if (layout.extents() != extents) {
            std::stringstream ss;
            ss << "extents `" << extents << "` and `" << layout.extents() << "` are different";
            throw std::invalid_argument(ss.str());
        }
    }

    if (layouts[0].size() == 0) {
        return;
    }

    // The dimensions that are left after joining, starting with the last one
    std::array<size_t, MAX_RANK> sizes{1};
    std::array<std::array<ssize_t, N>, MAX_RANK> strides{};
    size_t rank = 0;
    for (size_t axis = extents.size(); axis-- > 0;) {
        if (extents[axis] == 1) {
            continue;
        }

        bool joined = rank > 0;
        for (size_t k = 0; k < N && joined; ++k) {
            joined = layouts[k].strides(axis) == strides[rank - 1][k] * static_cast<ssize_t>(sizes[rank - 1]);
        }

        if (joined) {
            sizes[rank - 1] *= extents[axis];
        } else {
            sizes[rank] = extents[axis];
            for (size_t k = 0; k < N; ++k) {
                strides[rank][k] = layouts[k].strides(axis);
            }
            ++rank;
        }
    }

    std::array<ssize_t, N> offsets;
    for (size_t k = 0; k < N; ++k) {
        offsets[k] = layouts[k].offset();
    }

    std::array<size_t, MAX_RANK> index{};
    while (true) {
        func(offsets, strides[0], sizes[0]);

        // Move to the next row
        size_t dim = 1;
        for (; dim < rank; ++dim) {
            const bool is_last = ++index[dim] == sizes[dim];
            const ssize_t steps = is_last ? 1 - static_cast<ssize_t>(sizes[dim]) : 1;
            for (size_t k = 0; k < N; ++k) {
                offsets[k] += steps * strides[dim][k];
            }
            if (!is_last) {
                break;
            }
            index[dim] = 0;
        }
        if (dim >= rank) {
            return;
        }
    }
}
