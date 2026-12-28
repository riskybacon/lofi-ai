/**
 * @brief Optimizers, which change the parameters of a model to make its loss smaller
 */
#pragma once

#include <cmath>
#include <concepts>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include <lofi/tensor.hpp>

/**
 * @brief A learning rate that increases at first, and then decreases like a cosine
 *
 * The averages of Adam are not reliable in the first steps, so these should be small. Small steps at
 * the end help to find the lowest point nearby.
 */
template <std::floating_point T>
T cosine_learning_rate(const size_t step, const size_t num_steps, const size_t warmup_steps, const T max, const T min) {
    if (step < warmup_steps) {
        return max * static_cast<T>(step + 1) / static_cast<T>(warmup_steps);
    }
    const T progress = static_cast<T>(step - warmup_steps) / static_cast<T>(num_steps - warmup_steps);
    return min + (max - min) * T(0.5) * (1 + std::cos(std::numbers::pi_v<T> * progress));
}

template <std::floating_point T>
struct AdamOptions {
    T beta1 = 0.9;   //< How much of the average gradient to keep in each step
    T beta2 = 0.999; //< The same for the average of the squared gradient
    T eps = 1e-8;    //< Prevents a division by zero
};

/**
 * @brief Adam, like in torch.optim.Adam. See https://arxiv.org/abs/1412.6980
 *
 * It follows the average gradient of the last steps instead of only the current one. Each element is
 * divided by the usual size of its gradient, so that all of them change at a similar speed.
 */
template <std::floating_point T, Device D = Device::CPU>
class Adam {
    struct State {
        Tensor<T, D> parameter;
        Tensor<T, D> mean;   //< The average gradient
        Tensor<T, D> square; //< The average of the squared gradient
    };

    std::vector<State> states_;
    AdamOptions<T> options_;
    size_t num_steps_ = 0;

  public:
    explicit Adam(const std::span<const Tensor<T, D>> parameters, const AdamOptions<T> &options = {})
        : options_(options) {
        for (const auto &p : parameters) {
            if (p.layout().has_repeats()) {
                throw std::invalid_argument("Adam: can't change a broadcast tensor, because its elements are repeated");
            }
            states_.push_back({p, Tensor<T, D>::zeros_like(p), Tensor<T, D>::zeros_like(p)});
        }
    }

    /**
     * @brief Change the parameters once, with the gradients that backward() gave them
     */
    void step(const T learning_rate) {
        const auto [beta1, beta2, eps] = options_;

        ++num_steps_;
        const T mean_scale = 1 / (1 - std::pow(beta1, static_cast<T>(num_steps_)));
        const T square_scale = 1 / (1 - std::pow(beta2, static_cast<T>(num_steps_)));

        const lofi::AdamStep<T> func{learning_rate, beta1, beta2, eps, mean_scale, square_scale};
        for (const auto &[parameter, mean, square] : states_) {
            for_each_element(func, parameter.elements(), mean.elements(), square.elements(),
                             parameter.grad().elements());
            for (const auto &changed : {parameter, mean, square}) {
                changed.node()->data->mark_changed();
            }
        }
    }
};
