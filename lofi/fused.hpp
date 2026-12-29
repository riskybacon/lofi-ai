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

#include <lofi/shared/tensor_view.hpp>
#include <lofi/tensor.hpp>

inline void check_no_grad(const std::string_view name) {
    if (!no_grad_) {
        throw std::logic_error(std::format("{}: has no gradient, so it is only possible inside of no_grad", name));
    }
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
 * @brief rms_norm(x, weight, eps), which the operation that gets this can compute together with its own result
 */
template <std::floating_point T, Device D>
struct RmsNormed {
    Tensor<T, D> x;
    Tensor<T, D> weight;
    T eps;

    extent_type extents() const { return x.extents(); }
    size_t extents(const size_t axis) const { return x.extents(axis); }

    /**
     * @brief The normalized tensor, if there is nothing to compute it together with
     */
    template <std::floating_point To>
    Tensor<To, D> to() const {
        return rms_norm_to<To>(x, weight, eps);
    }
};

/**
 * @brief What can be multiplied with a weight that has elements of the type In
 */
template <typename X, typename In, Device D>
concept ProductInput = std::same_as<X, Tensor<In, D>> || std::same_as<X, RmsNormed<product_type<In>, D>>;

/**
 * @brief Calls func(x), or func(x, weight, eps) with the parts of RmsNormed
 */
auto with_parts(const auto &x, const auto func) {
    if constexpr (requires { x.eps; }) {
        return func(x.x.elements(), x.weight.elements(), x.eps);
    } else {
        return func(x.elements());
    }
}

/**
 * @brief matmul(x, weight) for up to three weights
 *
 * With BF16 and a single row, like the next token of a text, this is one kernel on the GPU. The weights then have to be
 * transposed, like the ones of Linear in a model from Hugging Face.
 *
 * @param x A tensor, or RmsNormed. The same kernel then also computes the norm.
 */
template <typename In, Device D, ProductInput<In, D> X, std::same_as<Tensor<In, D>>... More>
    requires(sizeof...(More) <= 2)
std::array<Tensor<product_type<In>, D>, 1 + sizeof...(More)> matmul_each(const X &x, const Tensor<In, D> &weight,
                                                                         const More &...more) {
    check_no_grad("matmul_each");
    if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t>) {
        using Out = Tensor<product_type<In>, D>;
        const std::array outs{Out::empty(matmul_extents(x.extents(), weight.extents())),
                              Out::empty(matmul_extents(x.extents(), more.extents()))...};
        const bool done = with_parts(x, [&](const auto &row, const auto &...norm) {
            return [&]<size_t... I>(std::index_sequence<I...>) {
                return multiply_with_vector(std::vector{times_vector(outs[0].elements(), row, weight.elements()),
                                                        times_vector(outs[1 + I].elements(), row, more.elements())...},
                                            norm...);
            }(std::index_sequence_for<More...>{});
        });
        if (done) {
            return outs;
        }
    }
    const auto x_in_products = x.template to<In>();
    return {matmul(x_in_products, weight), matmul(x_in_products, more)...};
}

/**
 * @brief (silu(matmul(x, gate)) * matmul(x, weight)).to<To>(), the first part of an MLP with a gate
 *
 * With BF16 and a single row, this is one kernel on the GPU, see matmul_each().
 *
 * @param x A tensor, or RmsNormed
 */
template <std::floating_point To, typename In, Device D, ProductInput<In, D> X>
Tensor<To, D> gated_matmul_to(const X &x, const Tensor<In, D> &gate, const Tensor<In, D> &weight) {
    check_no_grad("gated_matmul_to");
    if (gate.extents() != weight.extents()) {
        throw std::invalid_argument("gated_matmul_to: the gate needs the same extents as the weight");
    }
    if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t>) {
        const auto out = Tensor<To, D>::empty(matmul_extents(x.extents(), weight.extents()));
        const bool done = with_parts(x, [&](const auto &row, const auto &...norm) {
            return gated_multiply_with_vector<product_type<In>>(times_vector(out.elements(), row, gate.elements()),
                                                                times_vector(out.elements(), row, weight.elements()),
                                                                norm...);
        });
        if (done) {
            return out;
        }
    }
    const auto x_in_products = x.template to<In>();
    return silu_multiply_to<To>(matmul(x_in_products, gate), matmul(x_in_products, weight));
}

/**
 * @brief What attention needs of a new token
 */
template <std::floating_point T, Device D>
struct TokenHeads {
    Tensor<T, D> queries; //< (heads, head_size)
    Tensor<T, D> keys;    //< (key_value_heads, head_size)
    Tensor<T, D> values;  //< The same
    Tensor<T, D> query_weight;
    Tensor<T, D> key_weight;
    T eps;
    Tensor<T, D> cos; //< (head_size / 2)
    Tensor<T, D> sin;
    Tensor<size_t, D> position; //< (1)
};

/**
 * @brief Attention for one new token: normalize and rotate its queries and keys, put its keys and values into the
 *        cache, and collect the values of all tokens up to this one
 *
 * On the GPU, these are three kernels. They know the position only when they run, so a CudaGraph works for all of them.
 * This is only possible for float, for heads with 128 elements, and if an even number of queries shares each key.
 *
 * @param cached_keys, cached_values (key_value_heads, context_size, head_size)
 * @return (heads, head_size)
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> attend_with_cache(const TokenHeads<T, D> &token, Tensor<To, D> cached_keys, Tensor<To, D> cached_values) {
    check_no_grad("attend_with_cache");
    const extent_type heads = token.queries.extents();
    const extent_type shared = token.keys.extents();
    if (heads.size() != 2 || shared.size() != 2 || heads[1] == 0 || heads[1] % 2 != 0 || shared[1] != heads[1] ||
        shared[0] == 0 || heads[0] % shared[0] != 0) {
        throw std::invalid_argument("attend_with_cache: the queries and keys need the same even head size, and the "
                                    "number of queries has to be a multiple of the number of keys");
    }
    const size_t n = heads[1];
    const extent_type weights = {n};
    const extent_type half = {n / 2};
    if (token.values.extents() != shared || token.query_weight.extents() != weights ||
        token.key_weight.extents() != weights || token.cos.extents() != half || token.sin.extents() != half ||
        token.position.extents() != extent_type{1} || cached_keys.rank() != 3 ||
        cached_keys.extents() != extent_type{shared[0], cached_keys.extents(1), n} ||
        cached_values.extents() != cached_keys.extents()) {
        throw std::invalid_argument("attend_with_cache: the extents don't fit together");
    }

    if constexpr (D == Device::CPU) {
        const auto rotate = [&](const Tensor<T> &x, const Tensor<T> &weight) {
            return rms_norm_and_rotate_to<To>(x, weight, token.eps, token.cos, token.sin);
        };
        const auto queries = rotate(token.queries, token.query_weight);
        const extent_type one_token = {shared[0], 1, n};
        cached_keys.index_copy(1, token.position, rotate(token.keys, token.key_weight).view(one_token));
        cached_values.index_copy(1, token.position, copy_to<To>(token.values).view(one_token));
        const Dims<Range> used = {{0, shared[0]}, {0, token.position.item() + 1}};
        const auto scores = matmul(queries.view({shared[0], heads[0] / shared[0], n}), cached_keys.slice(used).mT());
        const auto shares = masked_softmax_to<To>(scores, std::sqrt(static_cast<T>(n)), Tensor<T>({1}));
        return copy_to<To>(matmul(shares, cached_values.slice(used))).view(heads);
    } else {
        if (n != lofi::ATTENTION_HEAD_SIZE || heads[0] / shared[0] % lofi::ATTENTION_QUERIES != 0) {
            throw std::invalid_argument("attend_with_cache: there are only kernels for heads with 128 elements, and an "
                                        "even number of queries for each key");
        }
        const auto rotated = Tensor<To, D>::empty(heads);
        const auto out = Tensor<To, D>::empty(heads);
        attend_with_cache(
            out.elements(),
            lofi::NewToken<T, To>{.queries = aligned_pointer(token.queries.elements()),
                                  .keys = aligned_pointer(token.keys.elements()),
                                  .values = aligned_pointer(token.values.elements()),
                                  .query_weight = aligned_pointer(token.query_weight.elements()),
                                  .key_weight = aligned_pointer(token.key_weight.elements()),
                                  .eps = token.eps,
                                  .cos = aligned_pointer(token.cos.elements()),
                                  .sin = aligned_pointer(token.sin.elements()),
                                  .position = token.position.elements().data + token.position.layout().offset(),
                                  .rotated_queries = aligned_pointer(rotated.elements()),
                                  .cached_keys = aligned_pointer(cached_keys.elements()),
                                  .cached_values = aligned_pointer(cached_values.elements()),
                                  .context_size = cached_keys.extents(1),
                                  .heads = heads[0],
                                  .key_value_heads = shared[0]});
        return out;
    }
}
