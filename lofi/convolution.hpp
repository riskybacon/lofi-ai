/**
 * @brief Convolution of images on the CPU. The version for the GPU is in lofi/cudnn.hpp.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <format>
#include <memory>
#include <stdexcept>

#include <lofi/blas.hpp>
#include <lofi/device.hpp>
#include <lofi/layout.hpp>
#include <lofi/loops.hpp>

/**
 * @brief The extents of the result of a convolution, one position for each window. Throws if they don't fit.
 *
 * @param x Images, channels, rows and columns
 * @param weight Channels of the result, channels of x, and the rows and columns of a window
 */
inline extent_type convolution_extents(const Layout &x, const Layout &weight) {
    if (x.rank() != 4 || weight.rank() != 4) {
        throw std::invalid_argument("conv2d: needs images with extents (images, channels, rows, columns), and a weight "
                                    "with extents (channels of the result, channels, rows, columns)");
    }
    if (x.extents(1) != weight.extents(1)) {
        throw std::invalid_argument(std::format("conv2d: the images have {} channels, and the weight is for {}",
                                                x.extents(1), weight.extents(1)));
    }
    for (const size_t axis : {2, 3}) {
        if (weight.extents(axis) == 0 || weight.extents(axis) > x.extents(axis)) {
            throw std::invalid_argument(std::format("conv2d: a window of {} x {} doesn't fit into images of {} x {}",
                                                    weight.extents(2), weight.extents(3), x.extents(2), x.extents(3)));
        }
    }
    if (!x.is_compact() || !weight.is_compact()) {
        throw std::invalid_argument(
            "conv2d: the elements have to be stored row by row, without gaps. Use copy() first");
    }
    return {x.extents(0), weight.extents(0), x.extents(2) - weight.extents(2) + 1,
            x.extents(3) - weight.extents(3) + 1};
}

/**
 * @brief What to compute from the other two: y = the convolution of x with the weight, or a gradient of it
 *
 * For a gradient, y contains the gradient of the result, and x or the weight gets its own gradient.
 */
enum class Convolution { Result, GradientOfX, GradientOfWeight };

/**
 * @brief Call func(i, k) for each row of columns that are next to each other in the windows of an image
 *
 * The windows are a matrix with a column for each window, and a row for each position in a window. Element i + n of
 * the matrix is then element k + n of the image, for each n that is smaller than the number of windows side by side.
 */
template <typename Func>
void for_each_row_of_windows(const extent_type &x, const extent_type &weight, const Func &func) {
    size_t i = 0;
    for (size_t channel = 0; channel < weight[1]; ++channel) {
        for (size_t row = 0; row < weight[2]; ++row) {
            for (size_t col = 0; col < weight[3]; ++col) {
                for (size_t first_row = 0; first_row + weight[2] <= x[2]; ++first_row) {
                    func(i, (channel * x[2] + first_row + row) * x[3] + col);
                    i += x[3] - weight[3] + 1;
                }
            }
        }
    }
}

/**
 * @brief Compute one of the three tensors of a convolution, see Convolution
 *
 * Each channel of the result is the product of a row of weights with each window of an image. This copies the windows
 * next to each other, so that BLAS can compute all of these products at once.
 */
template <typename T>
void convolve(const Convolution what, const Elements<T> &y, const Elements<T> &x, const Elements<T> &weight) {
    const extent_type &xs = x.layout.extents();
    const extent_type &ys = y.layout.extents();
    const extent_type &ws = weight.layout.extents();
    const size_t image_size = xs[1] * xs[2] * xs[3];
    const size_t window_size = ws[1] * ws[2] * ws[3];
    const size_t num_windows = ys[2] * ys[3];

    const auto matrix = [](T *const data, const size_t rows, const size_t cols) {
        return Elements<T>{data, or_throw(Layout::create({rows, cols}))};
    };
    const auto transposed = [](const Elements<T> &a) {
        return Elements<T>{a.data, or_throw(a.layout.transpose(0, 1))};
    };
    const auto weights = matrix(weight.data + weight.layout.offset(), ws[0], window_size);
    if (what == Convolution::GradientOfWeight) {
        std::fill_n(weights.data, weight.layout.size(), T(0));
    }

    // One image at a time, because its windows then stay in the cache
    const auto copies = std::make_unique_for_overwrite<T[]>(window_size * num_windows);
    const auto windows = matrix(copies.get(), window_size, num_windows);
    for (size_t i = 0; i < xs[0]; ++i) {
        T *const image = x.data + x.layout.offset() + i * image_size;
        const auto results = matrix(y.data + y.layout.offset() + i * ws[0] * num_windows, ws[0], num_windows);

        if (what == Convolution::GradientOfX) {
            add_matmul(windows, transposed(weights), results, Before::Overwrite);
            std::fill_n(image, image_size, T(0));
            for_each_row_of_windows(xs, ws, [&](const size_t from, const size_t to) {
                for (size_t n = 0; n < ys[3]; ++n) {
                    image[to + n] += copies[from + n];
                }
            });
            continue;
        }
        for_each_row_of_windows(
            xs, ws, [&](const size_t to, const size_t from) { std::copy_n(image + from, ys[3], copies.get() + to); });
        if (what == Convolution::Result) {
            add_matmul(results, weights, windows, Before::Overwrite);
        } else {
            add_matmul(weights, results, transposed(windows));
        }
    }
}
