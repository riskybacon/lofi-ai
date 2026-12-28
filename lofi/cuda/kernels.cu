/**
 * @brief The kernels. nvcc compiles only this file, and lofi/cuda.hpp starts them by their names.
 *
 * Each name is an operation and an element type. The operation has to be in kernel_operations in
 * lofi/cuda.hpp.
 */
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include <lofi/shared/functions.hpp>
#include <lofi/shared/row_functions.hpp>
#include <lofi/shared/tensor_view.hpp>

using lofi::IndexError;
using lofi::MAX_RANK;
using lofi::TensorRows;
using lofi::TensorView;
using lofi::THREADS_PER_BLOCK;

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
 * @brief Several threads of a block that share the work for one result, like a sum
 *
 * One thread for each result would leave most of the GPU idle if there are only a few hundred of them.
 */
struct Team {
    unsigned size;
    unsigned distance; //< From one thread of the team to the next. 1, or 32 for threads in different warps.
    unsigned member;   //< The number of this thread in the team
    size_t result;     //< Which result it works on

    /**
     * @param size 32 if the terms are next to each other in memory: a warp is fastest if its threads read
     *             neighbors. Otherwise 8, and each warp works on 32 results next to each other.
     */
    __device__ explicit Team(const unsigned size) : size(size), distance(size == 32 ? 1 : 32) {
        const unsigned teams = THREADS_PER_BLOCK / size;
        member = threadIdx.x / distance % size;
        result = size_t{blockIdx.x} * teams + (size == 32 ? threadIdx.x / 32 : threadIdx.x % 32);
    }

    /**
     * @brief Combine the values of all members. Only member 0 gets the result. Every thread has to call this.
     */
    template <typename Value, typename Func>
    __device__ Value combine(Value value, const Func func) const {
        __shared__ Value values[THREADS_PER_BLOCK];
        values[threadIdx.x] = value;
        __syncthreads();
        if (member == 0) {
            for (unsigned i = 1; i < size; ++i) {
                value = func(value, values[threadIdx.x + i * distance]);
            }
        }
        return value;
    }

    /**
     * @brief The same, but all members get the result
     */
    template <typename Value, typename Func>
    __device__ Value combine_for_all(const Value value, const Func func) const {
        __shared__ Value results[THREADS_PER_BLOCK];
        const Value result = combine(value, func);
        if (member == 0) {
            results[threadIdx.x] = result;
        }
        __syncthreads();
        const Value shared = results[threadIdx.x - member * distance];
        __syncthreads(); // Before the next call changes it
        return shared;
    }
};

/**
 * @brief How a formula in lofi/shared/row_functions.hpp works along a row: a team shares it
 *
 * Every thread of a block has to call the same functions in the same order, even if there is no row for it.
 */
struct RowTeam {
    Team team;
    size_t n;     //< The size of a row
    bool has_row; //< The last block can have more teams than there are rows

    template <typename Func>
    __device__ void for_each(const Func func) const {
        for (size_t i = team.member; has_row && i < n; i += team.size) {
            func(i);
        }
    }

    template <typename Func>
    __device__ void once(const Func func) const {
        if (has_row && team.member == 0) {
            func();
        }
    }

    template <typename Func>
    __device__ auto sum(const Func func) const {
        std::remove_cvref_t<decltype(func(0))> sum = 0;
        for_each([&](const size_t i) { sum += func(i); });
        return team.combine_for_all(sum, [](const auto x, const auto y) { return x + y; });
    }

    template <typename Func>
    __device__ auto mean(const Func func) const {
        const auto total = sum(func);
        return total / static_cast<std::remove_const_t<decltype(total)>>(n);
    }

    template <typename Func>
    __device__ auto max(const Func func) const {
        // Without an element, a thread has the smallest number, which never replaces another one
        using T = std::remove_cvref_t<decltype(func(0))>;
        const auto larger = [](const T x, const T y) { return lofi::is_new_max(y, x) ? y : x; };
        T max = -std::numeric_limits<T>::infinity();
        for_each([&](const size_t i) { max = larger(max, func(i)); });
        return team.combine_for_all(max, larger);
    }
};

/**
 * @brief Call a formula from lofi/shared/row_functions.hpp for each row
 */
template <typename Func, typename... T>
__device__ void compute_rows(const Func func, const size_t n, const unsigned team_size,
                             const TensorRows<T> &...arrays) {
    const Team team(team_size);
    // Only find the rows here. Threads take different paths in with_position(), so they can't wait for each other.
    const auto row = [&]<typename U>(const TensorRows<U> &x) {
        U *first = nullptr;
        with_position(x.first, team.result, [&](const auto... position) { first = &x.first[position...]; });
        return lofi::Row<U>{first, x.stride};
    };
    [&](const auto... rows) { func(RowTeam{team, n, ((rows.data != nullptr) && ...)}, rows...); }(row(arrays)...);
}

/**
 * @brief Divide the elements along an axis into parts, and add up each of them
 *
 * @param out The sums, with one element along the axis for each part
 * @param first The first element of each part
 * @param part The number of each part. It has no data, only a view that counts them.
 * @param part_size The number of elements in each part. The last one can have fewer.
 * @param n The number of elements along the axis
 * @param stride The distance between them
 */
template <typename T>
__device__ void sum(const TensorView<T> &out, const TensorView<const T> &first, const TensorView<const T> &part,
                    const size_t part_size, const size_t n, const ssize_t stride, const unsigned team_size) {
    const Team team(team_size);
    T sum = 0;
    with_position(out, team.result, [&](const auto... position) {
        const size_t left = n - part.view[position...] * part_size;
        const T *x = &first[position...] + static_cast<ssize_t>(team.member) * stride;
        for (size_t i = team.member; i < part_size && i < left; i += team.size) {
            sum += *x;
            x += static_cast<ssize_t>(team.size) * stride;
        }
    });
    sum = team.combine(sum, [](const T x, const T y) { return x + y; });
    if (team.member == 0) {
        with_position(out, team.result, [&](const auto... position) { out[position...] = sum; });
    }
}

/**
 * @brief The index of the largest element along an axis, and of the first one if there are several
 */
template <typename T>
__device__ void argmax(const TensorView<size_t> &out, const TensorView<const T> &first, const size_t n,
                       const ssize_t stride, const unsigned team_size) {
    struct Max {
        T value;
        size_t index; //< n if there is none
    };
    const auto larger = [n](const Max x, const Max y) {
        if (x.index == n || y.index == n) {
            return x.index == n ? y : x;
        }
        if (lofi::is_new_max(y.value, x.value)) {
            return y;
        }
        const bool is_smaller = lofi::is_new_max(x.value, y.value);
        return is_smaller || x.index < y.index ? x : y;
    };

    const Team team(team_size);
    Max max{0, n};
    with_position(out, team.result, [&](const auto... position) {
        const T *x = &first[position...] + static_cast<ssize_t>(team.member) * stride;
        for (size_t i = team.member; i < n; i += team.size) {
            max = larger(max, {*x, i});
            x += static_cast<ssize_t>(team.size) * stride;
        }
    });
    max = team.combine(max, larger);
    if (team.member == 0) {
        with_position(out, team.result, [&](const auto... position) { out[position...] = max.index; });
    }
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

/**
 * @brief func(x...) for each element, where func can change all of them
 */
template <typename Func, typename T, typename... Others>
__device__ void update(const Func func, const TensorView<T> &x, const TensorView<Others> &...others) {
    for_element_of_thread(x, [&](const auto... position) { func(x[position...], others[position...]...); });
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

// Formulas for a row, with 2, 3 or 4 arrays
#define ROW_KERNEL_2(NAME, T, FORMULA)                                                                                 \
    __global__ void NAME##_##T(TensorRows<T> a, TensorRows<T> b, size_t n, unsigned team_size, FORMULA func) {         \
        compute_rows(func, n, team_size, a, b);                                                                        \
    }
#define ROW_KERNEL_3(NAME, T, FORMULA)                                                                                 \
    __global__ void NAME##_##T(TensorRows<T> a, TensorRows<T> b, TensorRows<T> c, size_t n, unsigned team_size,        \
                               FORMULA func) {                                                                         \
        compute_rows(func, n, team_size, a, b, c);                                                                     \
    }
#define ROW_KERNEL_4(NAME, T, FORMULA)                                                                                 \
    __global__ void NAME##_##T(TensorRows<T> a, TensorRows<T> b, TensorRows<T> c, TensorRows<T> d, size_t n,           \
                               unsigned team_size, FORMULA func) {                                                     \
        compute_rows(func, n, team_size, a, b, c, d);                                                                  \
    }

#define KERNELS(T)                                                                                                     \
    __global__ void accumulate_##T(TensorView<T> y, TensorView<const T> x) { accumulate(y, x); }                       \
    __global__ void sum_##T(TensorView<T> out, TensorView<const T> first, TensorView<const T> part, size_t part_size,  \
                            size_t n, ssize_t stride, unsigned team_size) {                                            \
        sum(out, first, part, part_size, n, stride, team_size);                                                        \
    }                                                                                                                  \
    __global__ void argmax_##T(TensorView<size_t> out, TensorView<const T> first, size_t n, ssize_t stride,            \
                               unsigned team_size) {                                                                   \
        argmax(out, first, n, stride, team_size);                                                                      \
    }                                                                                                                  \
    __global__ void gather_##T(TensorView<T> out, TensorView<const T> first, TensorView<const size_t> index, size_t n, \
                               ssize_t stride, IndexError *error) {                                                    \
        gather(out, first, index, n, stride, error);                                                                   \
    }                                                                                                                  \
    __global__ void scatter_add_##T(TensorView<T> first, TensorView<const T> g, TensorView<const size_t> index,        \
                                    size_t n, ssize_t stride, IndexError *error) {                                     \
        scatter_add(first, g, index, n, stride, error);                                                                \
    }                                                                                                                  \
    __global__ void adam_step_##T(TensorView<T> parameter, TensorView<T> mean, TensorView<T> square,                   \
                                  TensorView<T> grad, lofi::AdamStep<T> func) {                                        \
        update(func, parameter, mean, square, grad);                                                                   \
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
    KERNEL_2(gelu_gradient, T, lofi::GeluGradient)                                                                     \
    ROW_KERNEL_2(softmax, T, lofi::Softmax)                                                                            \
    ROW_KERNEL_3(softmax_gradient, T, lofi::SoftmaxGradient)                                                           \
    ROW_KERNEL_2(log_softmax, T, lofi::LogSoftmax)                                                                     \
    ROW_KERNEL_3(log_softmax_gradient, T, lofi::LogSoftmaxGradient)                                                    \
    ROW_KERNEL_4(standardize, T, lofi::Standardize<T>)                                                                 \
    ROW_KERNEL_4(standardize_gradient, T, lofi::StandardizeGradient)

extern "C" {
KERNELS(float)
KERNELS(double)
}
