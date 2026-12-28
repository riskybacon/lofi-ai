/**
 * @brief The kernels. nvcc compiles only this file, and lofi/cuda.hpp starts them by their names.
 *
 * Each name is an operation and an element type. The operation has to be in kernel_operations in
 * lofi/cuda.hpp.
 */
#include <cstddef>
#include <utility>

#include <lofi/shared/functions.hpp>
#include <lofi/shared/tensor_view.hpp>

using lofi::IndexError;
using lofi::MAX_RANK;
using lofi::TensorView;

/**
 * @brief Call func with the position of element i of x, counted row by row, if there is one
 *
 * Dividing is slow on the GPU, so this stops at the first dimension that is large enough for i. All
 * dimensions before it have position 0, and the compiler leaves out their part of the math. Without gaps, a
 * tensor only has one dimension here, because kernel_views() joins them. That needs no division.
 *
 * @param later The position in the dimensions after Axis
 */
template <size_t Axis = MAX_RANK - 1, typename T, typename Func>
__device__ void with_position(const TensorView<T> &x, const size_t i, const Func func, const auto... later) {
    if (i < x.extents(Axis)) {
        [&]<size_t... Before>(std::index_sequence<Before...>) {
            func((Before * 0)..., i, later...);
        }(std::make_index_sequence<Axis>{});
    } else if constexpr (Axis > 0) {
        with_position<Axis - 1>(x, i / x.extents(Axis), func, i % x.extents(Axis), later...);
    }
}

/**
 * @brief Call func with the position of one element of x, a different one in each thread. Threads without one
 *        do nothing.
 */
template <typename T, typename Func>
__device__ void for_element_of_thread(const TensorView<T> &x, const Func func) {
    with_position(x, size_t{blockIdx.x} * blockDim.x + threadIdx.x, func);
}

/**
 * @brief out = func(x...) for each element. out can be the same tensor as one of the inputs.
 */
template <typename Func, typename T, typename... In>
__device__ void elementwise(const Func func, const TensorView<T> &out, const TensorView<In> &...x) {
    for_element_of_thread(out, [&](const auto... position) { out[position...] = func(x[position...]...); });
}

/**
 * @brief y += x. No element of y may be repeated, because several threads would then change it at the same time.
 */
template <typename T>
__device__ void accumulate(const TensorView<T> &y, const TensorView<const T> &x) {
    for_element_of_thread(y, [&](const auto... position) { y[position...] += x[position...]; });
}

/**
 * @brief Divide the elements along an axis into parts, and add up each of them
 *
 * Part i has the elements i, i + num_parts, i + 2 * num_parts, and so on. Threads next to each other then read
 * elements next to each other, which is much faster than if each thread had its own range.
 *
 * @param out The sums, with num_parts elements along the axis
 * @param first The first element of each part
 * @param part The number of each part. It has no data, only a view that counts them.
 * @param n The number of elements along the axis
 * @param stride The distance between them
 */
template <typename T>
__device__ void sum(const TensorView<T> &out, const TensorView<const T> &first, const TensorView<const T> &part,
                    const size_t num_parts, const size_t n, const ssize_t stride) {
    for_element_of_thread(out, [&](const auto... position) {
        const T *x = &first[position...];
        T sum = 0;
        for (size_t i = part.view[position...]; i < n; i += num_parts) {
            sum += *x;
            x += static_cast<ssize_t>(num_parts) * stride;
        }
        out[position...] = sum;
    });
}

/**
 * @brief The index of the largest element along an axis
 */
template <typename T>
__device__ void argmax(const TensorView<size_t> &out, const TensorView<const T> &first, const size_t n,
                       const ssize_t stride) {
    for_element_of_thread(out, [&](const auto... position) {
        const T *x = &first[position...];
        T max = *x;
        size_t index = 0;
        for (size_t i = 1; i < n; ++i) {
            x += stride;
            if (lofi::is_new_max(*x, max)) {
                max = *x;
                index = i;
            }
        }
        out[position...] = index;
    });
}

/**
 * @brief Call func with the distance to the element that index selects. If it is out of range, only report that.
 */
template <typename Func>
__device__ void with_selected(const size_t index, const size_t n, const ssize_t stride, IndexError *error,
                              const Func func) {
    if (index < n) {
        func(static_cast<ssize_t>(index) * stride);
    } else {
        error->index = index;
        error->size = n;
    }
}

/**
 * @brief out = the elements of x that index selects along an axis
 *
 * @param first The elements that index 0 would select
 */
template <typename T>
__device__ void gather(const TensorView<T> &out, const TensorView<const T> &first,
                       const TensorView<const size_t> &index, const size_t n, const ssize_t stride, IndexError *error) {
    for_element_of_thread(out, [&](const auto... position) {
        with_selected(index[position...], n, stride, error,
                      [&](const ssize_t distance) { out[position...] = (&first[position...])[distance]; });
    });
}

/**
 * @brief Add g to the elements that index selects. Several threads can select the same one.
 */
template <typename T>
__device__ void scatter_add(const TensorView<T> &first, const TensorView<const T> &g,
                            const TensorView<const size_t> &index, const size_t n, const ssize_t stride,
                            IndexError *error) {
    for_element_of_thread(g, [&](const auto... position) {
        with_selected(index[position...], n, stride, error,
                      [&](const ssize_t distance) { atomicAdd(&(&first[position...])[distance], g[position...]); });
    });
}

template <typename T>
__device__ void fill(const TensorView<T> &y, const T value) {
    for_element_of_thread(y, [&](const auto... position) { y[position...] = value; });
}

// One input
#define KERNEL_1(NAME, T, FORMULA)                                                                                     \
    __global__ void NAME##_##T(TensorView<T> out, TensorView<const T> x, FORMULA func) { elementwise(func, out, x); }

// Two inputs
#define KERNEL_2(NAME, T, FORMULA)                                                                                     \
    __global__ void NAME##_##T(TensorView<T> out, TensorView<const T> x, TensorView<const T> y, FORMULA func) {        \
        elementwise(func, out, x, y);                                                                                  \
    }

#define KERNELS(T)                                                                                                     \
    __global__ void accumulate_##T(TensorView<T> y, TensorView<const T> x) { accumulate(y, x); }                       \
    __global__ void sum_##T(TensorView<T> out, TensorView<const T> first, TensorView<const T> part, size_t num_parts,  \
                            size_t n, ssize_t stride) {                                                                \
        sum(out, first, part, num_parts, n, stride);                                                                   \
    }                                                                                                                  \
    __global__ void argmax_##T(TensorView<size_t> out, TensorView<const T> first, size_t n, ssize_t stride) {          \
        argmax(out, first, n, stride);                                                                                 \
    }                                                                                                                  \
    __global__ void gather_##T(TensorView<T> out, TensorView<const T> first, TensorView<const size_t> index, size_t n, \
                               ssize_t stride, IndexError *error) {                                                    \
        gather(out, first, index, n, stride, error);                                                                   \
    }                                                                                                                  \
    __global__ void scatter_add_##T(TensorView<T> first, TensorView<const T> g, TensorView<const size_t> index,        \
                                    size_t n, ssize_t stride, IndexError *error) {                                     \
        scatter_add(first, g, index, n, stride, error);                                                                \
    }                                                                                                                  \
    __global__ void fill_##T(TensorView<T> y, T value) { fill(y, value); }                                             \
    KERNEL_1(copy, T, lofi::Copy)                                                                                      \
    KERNEL_1(add_number, T, lofi::AddNumber<T>)                                                                        \
    KERNEL_1(multiply_number, T, lofi::MultiplyNumber<T>)                                                              \
    KERNEL_1(divide_number, T, lofi::DivideNumber<T>)                                                                  \
    KERNEL_1(number_subtract, T, lofi::NumberSubtract<T>)                                                              \
    KERNEL_1(number_divide, T, lofi::NumberDivide<T>)                                                                  \
    KERNEL_1(pow, T, lofi::Pow<T>)                                                                                     \
    KERNEL_1(exp, T, lofi::Exp)                                                                                        \
    KERNEL_1(log, T, lofi::Log)                                                                                        \
    KERNEL_1(tanh, T, lofi::Tanh)                                                                                      \
    KERNEL_1(erf, T, lofi::Erf)                                                                                        \
    KERNEL_1(gelu, T, lofi::Gelu)                                                                                      \
    KERNEL_2(add, T, lofi::Add)                                                                                        \
    KERNEL_2(subtract, T, lofi::Subtract)                                                                              \
    KERNEL_2(multiply, T, lofi::Multiply)                                                                              \
    KERNEL_2(divide, T, lofi::Divide)                                                                                  \
    KERNEL_2(gelu_gradient, T, lofi::GeluGradient)

extern "C" {
KERNELS(float)
KERNELS(double)
}
