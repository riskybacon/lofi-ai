#pragma once
#include <array>
#include <concepts>
#include <cstddef>
#include <utility>

#include <lofi/layout.hpp>

/**
 * @brief One dimension of a loop over N layouts
 */
template <size_t N>
struct LoopDim {
    size_t size = 1;
    std::array<ssize_t, N> strides{};
};

/**
 * @brief The dimensions of a loop over several layouts with the same extents, starting with the last one
 *
 * Dimensions that are next to each other in all layouts are joined, and dimensions of size 1 are
 * left out. A scalar still gets one dimension, so there is always at least one.
 */
template <size_t N>
Dims<LoopDim<N>> loop_dims(const Layout (&layouts)[N]) {
    Dims<LoopDim<N>> dims;
    for (size_t axis = layouts[0].rank(); axis-- > 0;) {
        LoopDim<N> dim{layouts[0].extents(axis)};
        if (dim.size == 1) {
            continue;
        }

        bool joined = dims.size() > 0;
        for (size_t k = 0; k < N; ++k) {
            dim.strides[k] = layouts[k].strides(axis);
            joined = joined && dim.strides[k] == dims.back().strides[k] * static_cast<ssize_t>(dims.back().size);
        }

        if (joined) {
            dims.back().size *= dim.size;
        } else {
            dims.push_back(dim);
        }
    }

    if (dims.size() == 0) {
        dims.push_back({});
    }
    return dims;
}

/**
 * @brief Walk through several layouts with the same extents at the same time, one row at a time
 *
 * This visits the elements in the same order as the iterators of the layouts, but leaves the loop
 * over a row to func, where the compiler can optimize it. Rows are as long as possible: if all layouts
 * are row by row and without gaps, there is only one.
 *
 * @param func Called as func(offsets, strides, n). Element i of the row has the index
 *             offsets[k] + i * strides[k] in layout k, and the row has n elements.
 */
template <size_t N, typename Func>
void for_each_row(const Layout (&layouts)[N], Func func) {
    std::array<ssize_t, N> offsets;
    for (size_t k = 0; k < N; ++k) {
        assert_equal_extents(layouts[k].extents(), layouts[0].extents());
        offsets[k] = layouts[k].offset();
    }

    if (layouts[0].size() == 0) {
        return;
    }

    const auto dims = loop_dims(layouts);
    const auto move = [&](const size_t d, const ssize_t steps) {
        for (size_t k = 0; k < N; ++k) {
            offsets[k] += steps * dims[d].strides[k];
        }
    };

    std::array<size_t, MAX_RANK> index{};
    while (true) {
        func(std::as_const(offsets), dims[0].strides, dims[0].size);

        // Move to the next row. At the end of a dimension, go back to its start and move in the next one.
        size_t d = 1;
        for (; d < dims.size() && ++index[d] == dims[d].size; ++d) {
            index[d] = 0;
            move(d, 1 - static_cast<ssize_t>(dims[d].size));
        }
        if (d == dims.size()) {
            return;
        }
        move(d, 1);
    }
}

/**
 * @brief An array, and which of its elements to use in which order
 */
template <typename T>
struct Elements {
    T *data;
    Layout layout;

    Elements broadcast(const extent_type &extents) const { return {data, layout.broadcast(extents)}; }
};

/**
 * @brief Call func(a, b, ...) with the elements at each position of several arrays with the same extents
 *
 * The arguments are references, so func can change the elements.
 */
template <typename Func, typename... T>
    requires std::invocable<const Func &, T &...>
void for_each_element(Func func, const Elements<T> &...arrays) {
    [&]<size_t... K>(std::index_sequence<K...>) {
        for_each_row({arrays.layout...},
                     [func, ... data = arrays.data](const auto &offsets, const auto &strides, const size_t n) {
                         if (((strides[K] == 1) && ...)) {
                             // The same loop, but the compiler can use vector instructions
                             for (size_t i = 0; i < n; ++i) {
                                 func(data[offsets[K] + i]...);
                             }
                         } else {
                             for (size_t i = 0; i < n; ++i) {
                                 func(data[offsets[K] + i * strides[K]]...);
                             }
                         }
                     });
    }(std::index_sequence_for<T...>{});
}
