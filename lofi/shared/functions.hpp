/**
 * @brief Formulas for one element
 *
 * Each of these is one loop on the CPU, and one kernel on the GPU. nvcc compiles the kernels separately
 * from the rest of the program, so they can only use formulas that have a name here. A new formula also needs
 * a line in lofi/cuda/kernels.cu, and in kernel_operations in lofi/cuda.hpp.
 *
 * A formula with tensors, like `out.grad() * (cdf + x * pdf)`, is easier to write, but computes one tensor
 * for each operation in it. A name for the whole formula, like GeluGradient, avoids that. It is only worth
 * it where a measurement shows that it takes long.
 */
#pragma once

#include <cmath>
#include <concepts>
#include <numbers>
#include <type_traits>

namespace lofi {

struct Copy {
    static constexpr const char *name = "copy";

    template <typename T>
    constexpr T operator()(const T x) const {
        return x;
    }
};

struct Add {
    static constexpr const char *name = "add";

    template <typename T>
    constexpr T operator()(const T x, const T y) const {
        return x + y;
    }
};

struct Subtract {
    static constexpr const char *name = "subtract";

    template <typename T>
    constexpr T operator()(const T x, const T y) const {
        return x - y;
    }
};

struct Multiply {
    static constexpr const char *name = "multiply";

    template <typename T>
    constexpr T operator()(const T x, const T y) const {
        return x * y;
    }
};

struct Divide {
    static constexpr const char *name = "divide";

    template <typename T>
    constexpr T operator()(const T x, const T y) const {
        return x / y;
    }
};

// The same with a number instead of one of the tensors

template <typename T>
struct AddNumber {
    static constexpr const char *name = "add_number";

    T number;
    constexpr T operator()(const T x) const { return x + number; }
};

template <typename T>
struct MultiplyNumber {
    static constexpr const char *name = "multiply_number";

    T number;
    constexpr T operator()(const T x) const { return x * number; }
};

/**
 * @brief Only for the CPU. On the GPU, Tensor multiplies with 1 / number, like PyTorch, which divides on the CPU.
 */
template <typename T>
struct DivideNumber {
    static constexpr const char *name = "divide_number";

    T number;
    constexpr T operator()(const T x) const { return x / number; }
};

template <typename T>
struct NumberSubtract {
    static constexpr const char *name = "number_subtract";

    T number;
    constexpr T operator()(const T x) const { return number - x; }
};

template <typename T>
struct NumberDivide {
    static constexpr const char *name = "number_divide";

    T number;
    constexpr T operator()(const T x) const { return number / x; }
};

template <std::floating_point T>
struct Pow {
    static constexpr const char *name = "pow";

    T exponent;
    constexpr T operator()(const T x) const { return std::pow(x, exponent); }
};

struct Exp {
    static constexpr const char *name = "exp";

    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return std::exp(x);
    }
};

struct Log {
    static constexpr const char *name = "log";

    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return std::log(x);
    }
};

struct Tanh {
    static constexpr const char *name = "tanh";

    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return std::tanh(x);
    }
};

struct Erf {
    static constexpr const char *name = "erf";

    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return std::erf(x);
    }
};

/**
 * @brief The probability that a normally distributed number is smaller than x
 */
template <std::floating_point T>
constexpr T normal_cdf(const T x) {
    constexpr T inverse_root = std::numbers::sqrt2_v<T> / 2; // 1 / sqrt(2). A division takes much longer on the GPU.
    return T(0.5) * (1 + std::erf(x * inverse_root));
}

/**
 * @brief The derivative of normal_cdf()
 */
template <std::floating_point T>
constexpr T normal_pdf(const T x) {
    constexpr T inverse_root = std::numbers::inv_sqrtpi_v<T> / std::numbers::sqrt2_v<T>; // 1 / sqrt(2 * pi)
    return std::exp(T(-0.5) * x * x) * inverse_root;
}

struct Gelu {
    static constexpr const char *name = "gelu";

    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return x * normal_cdf(x);
    }
};

/**
 * @brief The gradient of x, from the gradient of y = Gelu(x)
 */
struct GeluGradient {
    static constexpr const char *name = "gelu_gradient";

    template <std::floating_point T>
    constexpr T operator()(const T y_grad, const T x) const {
        return y_grad * (normal_cdf(x) + x * normal_pdf(x));
    }
};

/**
 * @brief x / y, but the last digit can be wrong on the GPU, and the result is 0 if y is larger than 2^126
 *
 * A normal division checks each element for a slow case, and this one doesn't. Only for results that are rounded again,
 * or where nobody needs the last digit.
 */
template <std::floating_point T>
constexpr T divide_fast(const T x, const T y) {
#ifdef __CUDA_ARCH__
    if constexpr (std::is_same_v<T, float>) {
        return __fdividef(x, y);
    }
#endif
    return x / y;
}

struct Silu {
    static constexpr const char *name = "silu";

    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return x / (1 + std::exp(-x));
    }
};

/**
 * @brief The gradient of x, from the gradient of y = Silu(x)
 */
struct SiluGradient {
    static constexpr const char *name = "silu_gradient";

    template <std::floating_point T>
    constexpr T operator()(const T y_grad, const T x) const {
        const T sigmoid = 1 / (1 + std::exp(-x));
        return y_grad * sigmoid * (1 + x * (1 - sigmoid));
    }
};

struct Relu {
    static constexpr const char *name = "relu";

    template <std::floating_point T>
    constexpr T operator()(const T x) const {
        return x <= 0 ? 0 : x; // NaN stays NaN
    }
};

/**
 * @brief The gradient of x, from the gradient of y = Relu(x)
 */
struct ReluGradient {
    static constexpr const char *name = "relu_gradient";

    template <std::floating_point T>
    constexpr T operator()(const T y_grad, const T y) const {
        return y <= 0 ? 0 : y_grad;
    }
};

/**
 * @brief For a layer where x decides how much of y is used
 */
struct SiluMultiply {
    static constexpr const char *name = "silu_multiply";

    template <std::floating_point T>
    constexpr T operator()(const T x, const T y) const {
        const T share = divide_fast(x, 1 + std::exp(-x)); // Silu, which has the same bits as in PyTorch
        return share * y;
    }
};

/**
 * @brief The same with a share between 0 and 1. y can have another type.
 */
struct SigmoidMultiply {
    static constexpr const char *name = "sigmoid_multiply";

    template <std::floating_point T, typename Y>
    constexpr T operator()(const T x, const Y y) const {
        return divide_fast(static_cast<T>(y), 1 + std::exp(-x));
    }
};

/**
 * @brief Rotates the point (x, y) around (0, 0), by an angle with this cosine and sine
 */
struct Rotate {
    static constexpr const char *name = "rotate";

    template <std::floating_point T>
    constexpr void operator()(T &out_x, T &out_y, const T &x, const T &y, const T &cos, const T &sin) const {
        const T rotated_x = x * cos - y * sin;
        const T rotated_y = y * cos + x * sin;
        out_x = rotated_x;
        out_y = rotated_y;
    }
};

/**
 * @brief One step of Adam for one element, see lofi/optim.hpp
 */
template <typename T>
struct AdamStep {
    static constexpr const char *name = "adam_step";

    T learning_rate;
    T beta1;
    T beta2;
    T eps;
    T mean_scale; //< The averages start at zero, so they are too small in the first steps. This corrects them.
    T square_scale;
    T keep; //< How much of the parameter is left after the weight decay. 1 without it.

    constexpr void operator()(T &parameter, T &mean, T &square, const T &grad) const {
        mean = beta1 * mean + (1 - beta1) * grad;
        square = beta2 * square + (1 - beta2) * grad * grad;
        parameter = keep * parameter - learning_rate * (mean * mean_scale) / (std::sqrt(square * square_scale) + eps);
    }
};

/**
 * @brief Whether max() should prefer x to the largest element so far. NaN counts as the largest, like in PyTorch.
 */
template <typename T>
constexpr bool is_new_max(const T x, const T max) {
    return x > max || (x != x && max == max);
}

} // namespace lofi
