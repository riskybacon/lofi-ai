/**
 * @brief What a kernel gets instead of a Tensor
 */
#pragma once

#include <cstddef>
#include <type_traits>

#include <lofi/shared/tiles/tiles.hpp>

namespace lofi {

/**
 * @brief Elements in memory, and where each of them is
 *
 *     out[row, column] = x[row, column];
 *
 * It doesn't own the memory and has no gradient, so it can be an argument of a kernel. Every view has
 * MAX_RANK dimensions, so that a kernel works for tensors with any number of them.
 */
template <typename T>
struct TensorView {
    T *data;
    View<MAX_RANK> view;

    /**
     * @brief The element at a position. Doesn't check it.
     */
    constexpr T &operator[](const auto... position) const { return data[view[position...]]; }

    constexpr size_t extents(const size_t axis) const { return view.extents(axis); }
};

/**
 * @brief The rows of a tensor along an axis
 */
template <typename T>
struct TensorRows {
    TensorView<T> first; //< The first element of each row
    ssize_t stride;      //< From one element of a row to the next
};

/**
 * @brief Matrices with the same extents, in the last two dimensions of a tensor
 */
template <typename T>
struct MatrixView {
    T *data;
    View<MAX_RANK - 2> batch; //< The first element of each matrix
    View<2> matrix;           //< The elements of the first one, relative to its first element

    /**
     * @brief The first element of a matrix
     */
    constexpr T *first(const auto... position) const { return data + static_cast<ssize_t>(batch[position...]); }
};

/**
 * @brief The number of threads in each block of a kernel
 */
inline constexpr unsigned THREADS_PER_BLOCK = 256;

/**
 * @brief The rows and columns of the result that each block of a matmul with tensor cores computes
 */
inline constexpr size_t MATMUL_TILE = 64;

/**
 * @brief Where kernels report an index that is out of range, because they can't throw
 */
struct IndexError {
    size_t index;
    size_t size; //< The number of elements that the index could select. 0 if there was no error.
};

// CUDA copies the arguments of a kernel byte by byte
static_assert(std::is_trivially_copyable_v<TensorView<float>> && std::is_trivially_copyable_v<MatrixView<float>>);

} // namespace lofi
