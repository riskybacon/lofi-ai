/**
 * @brief Optimizers, which change the parameters of a model to make its loss smaller
 */
#pragma once

#include <cmath>
#include <concepts>
#include <numbers>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

#include <lofi/nn.hpp>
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

/**
 * @brief Limit the length of the gradient, like torch.nn.utils.clip_grad_norm_. Call it before Adam::step().
 *
 * The gradients of all parameters are one long vector. If it is longer than max_norm, all of them get smaller by the
 * same factor, so the direction stays the same. An unusual batch then can't push the parameters far away, and doesn't
 * change the averages of Adam for many steps.
 *
 * @return The length before that. If it suddenly gets much larger, something is wrong with the training.
 */
template <std::floating_point T, Device D>
T clip_grad_norm(const std::vector<Tensor<T, D>> &parameters, const std::type_identity_t<T> max_norm) {
    no_grad ng_;
    auto sum = Tensor<T, D>::zeros({});
    for (const auto &parameter : parameters) {
        const auto grad = parameter.grad();
        sum += (grad * grad).sum();
    }
    const T norm = std::sqrt(sum.item());
    const T scale = max_norm / (norm + T(1e-6));
    if (!(scale >= 1)) { // Also if it is NaN, like in PyTorch
        for (const auto &parameter : parameters) {
            auto grad = parameter.grad();
            grad *= scale;
        }
    }
    return norm;
}

template <std::floating_point T>
struct SgdOptions {
    T momentum = 0; //< How much of its velocity a parameter keeps in each step, like 0.9
};

/**
 * @brief Stochastic gradient descent, like torch.optim.SGD
 *
 * Without momentum, a step is the gradient times the learning rate. With it, a parameter moves like a heavy ball: it
 * gets faster while the gradients point in the same direction, and they cancel out where they don't.
 *
 * Unlike with Adam, parameters with small gradients learn slowly. That works well for models of images.
 *
 * It is a Module like Adam, so save() and load() work.
 */
template <std::floating_point T, Device D = Device::CPU>
class SGD : public Module {
    std::vector<Tensor<T, D>> parameters_;
    std::vector<Tensor<T, D>> velocities_; //< One for each parameter, or none without momentum
    SgdOptions<T> options_;

  public:
    explicit SGD(const std::span<const Tensor<T, D>> parameters, const SgdOptions<T> &options = {})
        : options_(options) {
        for (const auto &p : parameters) {
            if (p.layout().has_repeats()) {
                throw std::invalid_argument("SGD: can't change a broadcast tensor, because its elements are repeated");
            }
            parameters_.push_back(p);
            if (options.momentum != 0) {
                velocities_.push_back(Tensor<T, D>::zeros_like(p));
            }
        }
    }

    /**
     * @brief Change the parameters once, with the gradients that backward() gave them
     */
    void step(const T learning_rate) {
        no_grad ng_;
        for (size_t i = 0; i < parameters_.size(); ++i) {
            auto change = parameters_[i].grad();
            if (!velocities_.empty()) {
                velocities_[i] *= options_.momentum;
                velocities_[i] += change;
                change = velocities_[i];
            }
            parameters_[i] -= change * learning_rate;
        }
    }

    auto members(this auto &self) { return std::tuple{not_trained("velocities", self.velocities_)}; }
};

template <std::floating_point T>
struct AdamOptions {
    T beta1 = 0.9;      //< How much of the average gradient to keep in each step
    T beta2 = 0.999;    //< The same for the average of the squared gradient
    T eps = 1e-8;       //< Prevents a division by zero
    T weight_decay = 0; //< Each step shrinks the parameters by this times the learning rate. It is then AdamW.
};

/**
 * @brief Adam, like in torch.optim.Adam, and AdamW. See https://arxiv.org/abs/1412.6980
 *
 * It follows the average gradient of the last steps instead of only the current one. Each element is
 * divided by the usual size of its gradient, so that all of them change at a similar speed.
 *
 * With a weight decay, it is torch.optim.AdamW: no parameter gets large without a reason. See
 * https://arxiv.org/abs/1711.05101. A weight decay that is added to the gradient instead, like the one of
 * torch.optim.Adam, would be divided by the size of the gradients, too.
 *
 * It is a Module, so save() and load() also work for what it remembers. The parameters belong to the model, and
 * aren't a part of that.
 */
template <std::floating_point T, Device D = Device::CPU>
class Adam : public Module {
    std::vector<Tensor<T, D>> parameters_;
    std::vector<Tensor<T, D>> means_;   //< The average gradient of each parameter
    std::vector<Tensor<T, D>> squares_; //< The average of the squared gradient
    Tensor<size_t> num_steps_ = Tensor<size_t>::zeros({});
    AdamOptions<T> options_;

  public:
    explicit Adam(const std::span<const Tensor<T, D>> parameters, const AdamOptions<T> &options = {})
        : options_(options) {
        for (const auto &p : parameters) {
            if (p.layout().has_repeats()) {
                throw std::invalid_argument("Adam: can't change a broadcast tensor, because its elements are repeated");
            }
            parameters_.push_back(p);
            means_.push_back(Tensor<T, D>::zeros_like(p));
            squares_.push_back(Tensor<T, D>::zeros_like(p));
        }
    }

    /**
     * @brief Change the parameters once, with the gradients that backward() gave them
     */
    void step(const T learning_rate) {
        const auto [beta1, beta2, eps, weight_decay] = options_;

        const size_t num_steps = num_steps_.item() + 1;
        num_steps_ = num_steps;
        const T mean_scale = 1 / (1 - std::pow(beta1, static_cast<T>(num_steps)));
        const T square_scale = 1 / (1 - std::pow(beta2, static_cast<T>(num_steps)));
        const T keep = 1 - learning_rate * weight_decay;
        const lofi::AdamStep<T> func{learning_rate, beta1, beta2, eps, mean_scale, square_scale, keep};
        for (const auto &[parameter, mean, square] : zip(parameters_, means_, squares_)) {
            for_each_element(func, parameter.elements(), mean.elements(), square.elements(),
                             parameter.grad().elements());
            for (const auto &changed : {parameter, mean, square}) {
                changed.node()->data->mark_changed();
            }
        }
    }

    auto members(this auto &self) {
        return std::tuple{not_trained("means", self.means_), not_trained("squares", self.squares_),
                          not_trained("num_steps", self.num_steps_)};
    }
};
