/**
 * @brief Several operations as one kernel, for models that only predict
 *
 * Between two matrix products, a model often has a few small operations, and then a conversion to BF16. On the GPU,
 * each one is a kernel that waits for the one before it. These functions do all of it with one kernel. To is the type
 * of the result, which is only rounded at the end.
 *
 * They have no gradients, so they are only possible inside of no_grad. On the CPU, they are the same as the separate
 * operations.
 */
#pragma once

#include <array>
#include <concepts>
#include <format>
#include <stdexcept>
#include <stdfloat>
#include <string_view>
#include <utility>
#include <vector>

#include <lofi/tensor.hpp>

inline void check_no_grad(const std::string_view name) {
    if (!no_grad_) {
        throw std::logic_error(std::format("{}: has no gradient, so it is only possible inside of no_grad", name));
    }
}

/**
 * @brief matmul(x, weight) for up to three weights
 *
 * With BF16 and a single row, like the next token of a text, this is one kernel on the GPU. The weights then have to be
 * transposed, like the ones of Linear in a model from Hugging Face.
 */
template <typename In, Device D, std::same_as<Tensor<In, D>>... Weights>
    requires(sizeof...(Weights) <= 3)
std::array<Tensor<product_type<In>, D>, sizeof...(Weights)> matmul_each(const Tensor<In, D> &x,
                                                                        const Weights &...weights) {
    check_no_grad("matmul_each");
    if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t>) {
        using T = product_type<In>;
        const std::array outs{Tensor<T, D>::empty(matmul_extents(x.extents(), weights.extents()))...};
        const auto products = [&]<size_t... I>(std::index_sequence<I...>) {
            return std::vector{times_vector(outs[I].elements(), x.elements(), weights.elements())...};
        }(std::index_sequence_for<Weights...>{});
        if (multiply_with_vector(products)) {
            return outs;
        }
    }
    return {matmul(x, weights)...};
}

/**
 * @brief x.copy().to<To>(), and always a copy without gaps. This one also has a gradient.
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> copy_to(const Tensor<T, D> &x) {
    if constexpr (std::same_as<To, T>) {
        return x.copy();
    } else {
        return x.template to<To>();
    }
}

/**
 * @brief rms_norm(x, weight, eps).to<To>()
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> rms_norm_to(const Tensor<T, D> &x, const Tensor<T, D> &weight, const T eps) {
    check_no_grad("rms_norm_to");
    if constexpr (D == Device::CPU) {
        return rms_norm(x, weight, eps).template to<To>();
    } else {
        if (x.rank() == 0 || weight.extents() != extent_type{x.extents(x.rank() - 1)}) {
            throw std::invalid_argument("rms_norm_to: needs one weight for each element of the last dimension");
        }
        const auto out = Tensor<To, D>::empty(x.extents());
        if constexpr (std::same_as<T, float>) {
            if (aligned_rms_normalize(out.elements(), x.elements(), weight.elements(), eps)) {
                return out;
            }
        }
        compute_rows(lofi::RmsNormalize<T>{eps}, x.rank() - 1, out.elements(), x.elements(),
                     weight.elements().broadcast(x.extents()));
        return out;
    }
}

/**
 * @brief rotate(rms_norm(x, weight, eps), cos, sin).to<To>(), for the queries and keys of attention
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> rms_norm_and_rotate_to(const Tensor<T, D> &x, const Tensor<T, D> &weight, const T eps,
                                     const Tensor<T, D> &cos, const Tensor<T, D> &sin) {
    check_no_grad("rms_norm_and_rotate_to");
    if constexpr (D == Device::CPU) {
        return rotate(rms_norm(x, weight, eps), cos, sin).template to<To>();
    } else {
        if (x.rank() == 0 || weight.extents() != extent_type{x.extents(x.rank() - 1)} || weight.size() % 2 != 0) {
            throw std::invalid_argument("rms_norm_and_rotate_to: needs an even size of the last dimension, and one "
                                        "weight for each element of it");
        }
        const size_t axis = x.rank() - 1;
        extent_type half = x.extents();
        half[axis] /= 2;
        const auto out = Tensor<To, D>::empty(x.extents());
        compute_rows(lofi::RmsNormalizeAndRotate<T>{eps}, axis, out.elements(), x.elements(),
                     weight.elements().broadcast(x.extents()), cos.elements().broadcast(half),
                     sin.elements().broadcast(half));
        return out;
    }
}

/**
 * @brief (x / divisor + mask).softmax(last dimension).to<To>(), for the scores of attention
 *
 * @param mask Is broadcast to the extents of x
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> masked_softmax_to(const Tensor<T, D> &x, const T divisor, const Tensor<T, D> &mask) {
    check_no_grad("masked_softmax_to");
    if (x.rank() == 0) {
        throw std::invalid_argument("masked_softmax_to: needs at least one dimension");
    }
    const auto all_masks = mask.elements().broadcast(x.extents()); // Throws if x would have to be broadcast
    if constexpr (D == Device::CPU) {
        return (x / divisor + mask).softmax(x.rank() - 1).template to<To>();
    } else {
        const auto out = Tensor<To, D>::empty(x.extents());
        compute_rows(lofi::MaskedSoftmax<T>{divisor}, x.rank() - 1, out.elements(), x.elements(), all_masks);
        return out;
    }
}

/**
 * @brief (silu(x) * y).to<To>(), where x decides how much of y is used
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> silu_multiply_to(const Tensor<T, D> &x, const Tensor<T, D> &y) {
    check_no_grad("silu_multiply_to");
    if constexpr (D == Device::CPU) {
        return (silu(x) * y).template to<To>();
    } else {
        const extent_type extents = or_throw(broadcast_extents(x.extents(), y.extents()));
        const auto out = Tensor<To, D>::empty(extents);
        compute_elements(lofi::SiluMultiply{}, out.elements(), x.elements().broadcast(extents),
                         y.elements().broadcast(extents));
        return out;
    }
}

/**
 * @brief (silu(matmul(x, gate)) * matmul(x, weight)).to<To>(), the first part of an MLP with a gate
 *
 * With BF16 and a single row, this is one kernel on the GPU, see matmul_each().
 */
template <std::floating_point To, typename In, Device D>
Tensor<To, D> gated_matmul_to(const Tensor<In, D> &x, const Tensor<In, D> &gate, const Tensor<In, D> &weight) {
    check_no_grad("gated_matmul_to");
    if (gate.extents() != weight.extents()) {
        throw std::invalid_argument("gated_matmul_to: the gate needs the same extents as the weight");
    }
    if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t>) {
        const auto out = Tensor<To, D>::empty(matmul_extents(x.extents(), weight.extents()));
        if (gated_multiply_with_vector<product_type<In>>(
                times_vector(out.elements(), x.elements(), gate.elements()),
                times_vector(out.elements(), x.elements(), weight.elements()))) {
            return out;
        }
    }
    return silu_multiply_to<To>(matmul(x, gate), matmul(x, weight));
}
