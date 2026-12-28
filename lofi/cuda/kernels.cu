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
 * @brief y += x
 *
 * @param has_repeats Whether several threads add to the same element of y
 */
template <typename T>
__device__ void accumulate(const TensorView<T> &y, const TensorView<const T> &x, const bool has_repeats) {
    for_element_of_thread(y, [&](const auto... position) {
        if (has_repeats) {
            atomicAdd(&y[position...], x[position...]);
        } else {
            y[position...] += x[position...];
        }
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
    __global__ void accumulate_##T(TensorView<T> y, TensorView<const T> x, bool has_repeats) {                         \
        accumulate(y, x, has_repeats);                                                                                 \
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
