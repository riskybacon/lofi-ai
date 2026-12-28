/**
 * @brief Formulas for one element
 *
 * Each of these is one loop on the CPU, and can be one kernel on the GPU. A formula with tensors, like
 * `out.grad() * (cdf + x * pdf)`, is easier to write, but computes one tensor for each operation in it.
 * That is only worth avoiding where a measurement shows that it takes long.
 */
#pragma once

#include <cmath>
#include <concepts>
#include <numbers>

namespace lofi {

/**
 * @brief The probability that a normally distributed number is smaller than x
 */
template <std::floating_point T>
constexpr T normal_cdf(const T x) {
    return T(0.5) * (1 + std::erf(x / std::numbers::sqrt2_v<T>));
}

/**
 * @brief The derivative of normal_cdf()
 */
template <std::floating_point T>
constexpr T normal_pdf(const T x) {
    return std::exp(T(-0.5) * x * x) * std::numbers::inv_sqrtpi_v<T> / std::numbers::sqrt2_v<T>;
}

struct Gelu {
    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return x * normal_cdf(x);
    }
};

/**
 * @brief The gradient of x, from the gradient of y = Gelu(x)
 */
struct GeluGradient {
    template <std::floating_point T>
    constexpr T operator()(const T y_grad, const T x) const {
        return y_grad * (normal_cdf(x) + x * normal_pdf(x));
    }
};

} // namespace lofi
