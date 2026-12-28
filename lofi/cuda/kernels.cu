/**
 * @brief The kernels. nvcc compiles only this file, and lofi/cuda.hpp starts them by their names.
 *
 * Each name is an operation and an element type, and has to be in kernel_names in lofi/cuda.hpp.
 */
#include <array>
#include <cstddef>
#include <utility>

#include <lofi/shared/tiles/tiles.hpp>

// Every layout is broadcast to this many dimensions, so one kernel is enough for all of them
using View = lofi::View<lofi::MAX_RANK>;

/**
 * @brief Call func with the position of one element, a different one in each thread
 */
template <typename Func>
__device__ void for_element_of_thread(const View &view, Func func) {
    size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    std::array<size_t, View::rank> position;
    for (size_t axis = View::rank; axis-- > 0;) {
        position[axis] = i % view.extents(axis);
        i /= view.extents(axis);
    }
    if (i == 0) { // Otherwise there are more threads than elements
        [&]<size_t... Axis>(std::index_sequence<Axis...>) {
            func(position[Axis]...);
        }(std::make_index_sequence<View::rank>{});
    }
}

/**
 * @brief y += x
 *
 * @param has_repeats Whether several threads add to the same element of y
 */
template <typename T>
__device__ void add(T *y, const T *x, const View &y_view, const View &x_view, const bool has_repeats) {
    for_element_of_thread(y_view, [&](const auto... position) {
        T &to = y[y_view[position...]];
        const T from = x[x_view[position...]];
        if (has_repeats) {
            atomicAdd(&to, from);
        } else {
            to += from;
        }
    });
}

template <typename T>
__device__ void fill(T *y, const View &y_view, const T value) {
    for_element_of_thread(y_view, [&](const auto... position) { y[y_view[position...]] = value; });
}

extern "C" {

__global__ void add_float(float *y, const float *x, const View y_view, const View x_view, const bool has_repeats) {
    add(y, x, y_view, x_view, has_repeats);
}

__global__ void add_double(double *y, const double *x, const View y_view, const View x_view, const bool has_repeats) {
    add(y, x, y_view, x_view, has_repeats);
}

__global__ void fill_float(float *y, const View y_view, const float value) { fill(y, y_view, value); }

__global__ void fill_double(double *y, const View y_view, const double value) { fill(y, y_view, value); }
}
