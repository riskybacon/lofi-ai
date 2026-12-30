/**
 * @brief Formulas for one row along an axis, like softmax
 *
 * These are for formulas that need a sum or a maximum over a row, and would otherwise compute many temporary
 * tensors. Like the formulas for one element, each is one loop on the CPU and one kernel on the GPU, and needs a
 * line in lofi/cuda/kernels.cu and in kernel_operations in lofi/cuda.hpp.
 *
 * axis does the work along the row, with one thread on the CPU and several on the GPU:
 *
 *  - axis.sum(f) is f(0) + f(1) + ..., axis.mean(f) is the same divided by the size, and axis.max(f) the largest
 *  - axis.for_each(f) calls f(i) for each element. A thread can only read what it has written itself, but the next
 *    sum can use all of it.
 *  - axis.once(f) calls f() once for the row, to write a result for all of it
 *
 * The first num_results arguments are results, and the others are only read.
 *
 * On the CPU, a number is a Simd, with the numbers of one or several neighboring rows. Formulas therefore use auto,
 * and exp(x) after `using std::exp` instead of std::exp(x).
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <sys/types.h>

namespace lofi {

/**
 * @brief Elements with the same distance from each one to the next
 */
template <typename T>
struct Row {
    T *data;
    ssize_t stride;

    constexpr T &operator[](const size_t i) const { return data[static_cast<ssize_t>(i) * stride]; }
};

struct Softmax {
    static constexpr const char *name = "softmax";
    static constexpr size_t num_results = 1;

    constexpr void operator()(const auto &axis, const auto out, const auto x) const {
        using std::exp;
        // Subtracting this doesn't change the result, but the largest exponent is 0, so that it can't overflow
        const auto max = axis.max([&](const size_t i) { return x[i]; });
        axis.for_each([&](const size_t i) { out[i] = exp(x[i] - max); });
        const auto inverse_sum = 1 / axis.sum([&](const size_t i) { return out[i]; });
        axis.for_each([&](const size_t i) { out[i] = out[i] * inverse_sum; });
    }
};

struct SoftmaxGradient {
    static constexpr const char *name = "softmax_gradient";
    static constexpr size_t num_results = 1;

    constexpr void operator()(const auto &axis, const auto x_grad, const auto y_grad, const auto y) const {
        const auto sum = axis.sum([&](const size_t i) { return y_grad[i] * y[i]; });
        axis.for_each([&](const size_t i) { x_grad[i] = y[i] * (y_grad[i] - sum); });
    }
};

struct LogSoftmax {
    static constexpr const char *name = "log_softmax";
    static constexpr size_t num_results = 1;

    constexpr void operator()(const auto &axis, const auto out, const auto x) const {
        using std::exp;
        using std::log;
        const auto max = axis.max([&](const size_t i) { return x[i]; });
        const auto log_sum = log(axis.sum([&](const size_t i) { return exp(x[i] - max); }));
        axis.for_each([&](const size_t i) { out[i] = x[i] - max - log_sum; });
    }
};

struct LogSoftmaxGradient {
    static constexpr const char *name = "log_softmax_gradient";
    static constexpr size_t num_results = 1;

    constexpr void operator()(const auto &axis, const auto x_grad, const auto y_grad, const auto y) const {
        using std::exp;
        const auto sum = axis.sum([&](const size_t i) { return y_grad[i]; });
        axis.for_each([&](const size_t i) { x_grad[i] = y_grad[i] - exp(y[i]) * sum; });
    }
};

/**
 * @brief Gives a row the mean 0 and the variance 1, and also returns what they were before
 */
template <typename T>
struct Standardize {
    static constexpr const char *name = "standardize";
    static constexpr size_t num_results = 3;

    T eps; //< Prevents a division by zero

    constexpr void operator()(const auto &axis, const auto out, const auto mean, const auto stddev,
                              const auto x) const {
        using std::sqrt;
        const auto row_mean = axis.mean([&](const size_t i) { return x[i]; });
        const auto variance = axis.mean([&](const size_t i) {
            const auto distance = x[i] - row_mean;
            return distance * distance;
        });
        const auto row_stddev = sqrt(variance + eps);
        const auto inverse_stddev = 1 / row_stddev;
        axis.for_each([&](const size_t i) { out[i] = (x[i] - row_mean) * inverse_stddev; });
        axis.once([&] {
            mean[0] = row_mean;
            stddev[0] = row_stddev;
        });
    }
};

struct StandardizeGradient {
    static constexpr const char *name = "standardize_gradient";
    static constexpr size_t num_results = 1;

    constexpr void operator()(const auto &axis, const auto x_grad, const auto y_grad, const auto y,
                              const auto stddev) const {
        // The mean and the variance also depend on x, which gives the second and the third part
        const auto mean = axis.mean([&](const size_t i) { return y_grad[i]; });
        const auto product = axis.mean([&](const size_t i) { return y_grad[i] * y[i]; });
        const auto inverse_stddev = 1 / stddev[0];
        axis.for_each([&](const size_t i) { x_grad[i] = (y_grad[i] - mean - y[i] * product) * inverse_stddev; });
    }
};

/**
 * @brief Divides a row by the root of its mean square, and multiplies it with a weight for each element
 */
template <typename T>
struct RmsNormalize {
    static constexpr const char *name = "rms_normalize";
    static constexpr size_t num_results = 1;

    T eps; //< Prevents a division by zero

    constexpr void operator()(const auto &axis, const auto out, const auto x, const auto weight) const {
        using std::sqrt;
        const auto inverse_size = 1 / sqrt(axis.mean([&](const size_t i) { return x[i] * x[i]; }) + eps);
        axis.for_each([&](const size_t i) { out[i] = x[i] * inverse_size * weight[i]; });
    }
};

/**
 * @brief The same, and then rotates number i of the first half of the row with number i of the second one, like Rotate
 *
 * cos and sin have only half as many elements.
 */
template <typename T>
struct RmsNormalizeAndRotate {
    static constexpr const char *name = "rms_normalize_and_rotate";
    static constexpr size_t num_results = 1;

    T eps;

    constexpr void operator()(const auto &axis, const auto out, const auto x, const auto weight, const auto cos,
                              const auto sin) const {
        using std::sqrt;
        const auto inverse_size = 1 / sqrt(axis.mean([&](const size_t i) { return x[i] * x[i]; }) + eps);
        const auto normed = [&](const size_t i) { return x[i] * inverse_size * weight[i]; };
        const size_t half = axis.n / 2;
        axis.for_each([&](const size_t i) {
            if (i < half) {
                out[i] = normed(i) * cos[i] - normed(i + half) * sin[i];
            } else {
                out[i] = normed(i) * cos[i - half] + normed(i - half) * sin[i - half];
            }
        });
    }
};

/**
 * @brief Softmax of x / divisor + mask, where the mask is -infinity for elements that aren't used
 *
 * out can have fewer bits than x, so this doesn't read it again. It computes exp() twice instead.
 */
template <typename T>
struct MaskedSoftmax {
    static constexpr const char *name = "masked_softmax";
    static constexpr size_t num_results = 1;

    T divisor;

    constexpr void operator()(const auto &axis, const auto out, const auto x, const auto mask) const {
        using std::exp;
        const T factor = 1 / divisor;
        const auto masked = [&](const size_t i) { return x[i] * factor + mask[i]; };
        const auto max = axis.max(masked);
        const auto inverse_sum = 1 / axis.sum([&](const size_t i) { return exp(masked(i) - max); });
        axis.for_each([&](const size_t i) { out[i] = exp(masked(i) - max) * inverse_sum; });
    }
};

} // namespace lofi
