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
#include <cstddef>
#include <format>
#include <limits>
#include <span>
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
 * @brief (sigmoid(x) * y).to<To>(), where x decides how much of y is used
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> sigmoid_multiply_to(const Tensor<T, D> &x, const Tensor<To, D> &y) {
    check_no_grad("sigmoid_multiply_to");
    if constexpr (D == Device::CPU) {
        return (y.template to<T>() / ((-x).exp() + T(1))).template to<To>();
    } else {
        const extent_type extents = or_throw(broadcast_extents(x.extents(), y.extents()));
        const auto out = Tensor<To, D>::empty(extents);
        compute_elements(lofi::SigmoidMultiply{}, out.elements(), x.elements().broadcast(extents),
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
    Tensor<std::bfloat16_t, D> result = {}; //< Without elements if nothing has computed it yet, see matmul_add_normed()

    extent_type extents() const { return x.extents(); }
    size_t extents(const size_t axis) const { return x.extents(axis); }

    /**
     * @brief The normalized tensor, if there is nothing to compute it together with
     */
    template <std::floating_point To>
    Tensor<To, D> to() const {
        if constexpr (std::same_as<To, std::bfloat16_t>) {
            if (result.size() > 0) {
                return result;
            }
        }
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
 * transposed, like the ones of Linear in a model from Hugging Face. With one weight and RmsNormed, it is also one for
 * up to 16 rows, if the weight isn't too large.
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
        if constexpr (!std::same_as<X, Tensor<In, D>> && sizeof...(More) == 0) {
            if (normalize_and_matmul(outs[0].elements(), x.x.elements(), x.weight.elements(), x.eps,
                                     weight.elements())) {
                return outs;
            }
        }
    }
    const auto x_in_products = x.template to<In>();
    return {matmul(x_in_products, weight), matmul(x_in_products, more)...};
}

/**
 * @brief (silu(matmul(x, gate)) * matmul(x, weight)).to<To>(), the first part of an MLP with a gate
 *
 * With BF16 and a single row, this is one kernel on the GPU, see matmul_each(). With more rows, it is one if the result
 * is also BF16.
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
        if constexpr (!std::same_as<X, Tensor<In, D>> && std::same_as<To, In>) {
            if (normalize_and_gated_matmul(out.elements(), x.x.elements(), x.weight.elements(), x.eps, gate.elements(),
                                           weight.elements())) {
                return out;
            }
        }
    }
    if constexpr (!std::same_as<X, Tensor<In, D>>) {
        // Normalized first, a single row can still have a fast kernel
        return gated_matmul_to<To>(x.template to<In>(), gate, weight);
    } else {
        if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t> && std::same_as<To, In>) {
            const auto out = Tensor<To, D>::empty(matmul_extents(x.extents(), weight.extents()));
            if (gated_matmul(out.elements(), x.elements(), gate.elements(), weight.elements())) {
                return out;
            }
        }
        return silu_multiply_to<To>(matmul(x, gate), matmul(x, weight));
    }
}

/**
 * @brief The same for a gate and a weight that are joined, so that one product can compute both
 *
 * @param x (..., rows, channels). A tensor, or RmsNormed
 * @param gate_and_weight (channels, 2 * columns), first the columns of the gate
 */
template <std::floating_point To, typename In, Device D, ProductInput<In, D> X>
Tensor<To, D> gated_matmul_to(const X &x, const Tensor<In, D> &gate_and_weight) {
    check_no_grad("gated_matmul_to");
    if (gate_and_weight.rank() != 2 || gate_and_weight.extents(1) % 2 != 0) {
        throw std::invalid_argument("gated_matmul_to: the gate and the weight have to be the halves of a matrix");
    }
    const size_t columns = gate_and_weight.extents(1) / 2;
    const auto half = [columns](const auto &x, const size_t i) {
        Dims<Range> parts;
        for (size_t axis = 0; axis + 1 < x.rank(); ++axis) {
            parts.push_back({0, x.extents(axis)});
        }
        parts.push_back({i * columns, (i + 1) * columns});
        return x.slice(parts);
    };
    if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t>) {
        // For these, a kernel that never writes the products can be faster
        const extent_type extents = x.extents();
        const size_t rows = num_elements(extents) / std::max<size_t>(extents[extents.size() - 1], 1);
        if (rows == 1 || (std::same_as<To, In> && prefers_gated_matmul(gate_and_weight.elements(), rows))) {
            return gated_matmul_to<To>(x, half(gate_and_weight, 0), half(gate_and_weight, 1));
        }
    }
    const auto both = matmul(x.template to<In>(), gate_and_weight);
    return silu_multiply_to<To>(half(both, 0), half(both, 1));
}

/**
 * @brief gelu(matmul_add(x, weight, bias)).to<To>(), the first part of an MLP
 *
 * On the GPU, this is one kernel if everything except the bias is in BF16.
 */
template <std::floating_point To, std::floating_point In, Device D>
Tensor<To, D> matmul_add_gelu_to(const Tensor<In, D> &x, const Tensor<In, D> &weight,
                                 const Tensor<product_type<In>, D> &bias) {
    check_no_grad("matmul_add_gelu_to");
    if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t> && std::same_as<To, In>) {
        const auto out = Tensor<To, D>::empty(matmul_extents(x.extents(), weight.extents()));
        if (matmul_add_gelu(out.elements(), x.elements(), weight.elements(), bias.elements())) {
            return out;
        }
    }
    return copy_to<To>(gelu(matmul_add(x, weight, bias)));
}

/**
 * @brief matmul_add(x, weight, z), for an operation that needs rms_norm() of it
 *
 * On the GPU with BF16, one kernel adds z and computes the norm, unless the next product can compute it faster.
 *
 * @param norm_weight, eps Of the norm
 */
template <std::floating_point In, Device D>
RmsNormed<product_type<In>, D>
matmul_add_normed(const Tensor<In, D> &x, const Tensor<In, D> &weight, const Tensor<product_type<In>, D> &z,
                  const Tensor<product_type<In>, D> &norm_weight, const product_type<In> eps) {
    check_no_grad("matmul_add_normed");
    if constexpr (D == Device::CUDA && std::same_as<In, std::bfloat16_t>) {
        const extent_type extents = matmul_extents(x.extents(), weight.extents());
        if (z.extents() == extents && norm_weight.extents() == extent_type{extents[extents.size() - 1]}) {
            const auto sum = Tensor<float, D>::empty(extents);
            const auto result = Tensor<In, D>::empty(extents);
            if (matmul_plus_and_normalize(sum.elements(), result.elements(), x.elements(), weight.elements(),
                                          z.elements(), norm_weight.elements(), eps)) {
                return {sum, norm_weight, eps, result};
            }
        }
    }
    return {matmul_add(x, weight, z), norm_weight, eps};
}

/**
 * @brief A mask for new tokens after `before` others. Each may use the ones before it and itself.
 *
 * @return (num_tokens, before + num_tokens), with 0 where a token may use another one, and -infinity where not
 */
template <std::floating_point T, Device D = Device::CPU>
Tensor<T, D> make_mask(const size_t num_tokens, const size_t before = 0) {
    no_grad ng_;
    const Tensor<T> mask({num_tokens, before + num_tokens});
    for (size_t i = 0; i < num_tokens; ++i) {
        mask.slice({{i, i + 1}, {before + i + 1, before + num_tokens}}) = -std::numeric_limits<T>::infinity();
    }
    return mask.template to<D>();
}

/**
 * @brief Which of some new tokens are neighbors in the same text, for attend_with_cache()
 *
 * They are the last ones of all new tokens. A group can have up to lofi::ATTENTION_GROUP tokens, so a long part of a
 * text is several groups, in the order of the text.
 */
template <Device D>
class TokenGroups {
    size_t num_single_ = 0;
    size_t num_tokens_ = 0;

  public:
    Tensor<size_t, D> first; //< The first token of each group, and the end of the last one. Empty without groups.
    Tensor<size_t, D> parts; //< The same for whole parts of texts, for linear_attention()
    Tensor<size_t, D> first_groups; //< Of each part

    TokenGroups() = default;

    /**
     * @param num_single The number of tokens before the first group
     * @param parts How many neighbors there are in each text
     */
    TokenGroups(const size_t num_single, const std::span<const size_t> parts) : num_single_(num_single) {
        std::vector<size_t> firsts = {num_single};
        std::vector<size_t> first_of_parts = {num_single};
        std::vector<size_t> first_groups;
        for (size_t left : parts) {
            first_groups.push_back(firsts.size() - 1);
            while (left > 0) {
                const size_t count = std::min(left, lofi::ATTENTION_GROUP);
                firsts.push_back(firsts.back() + count);
                left -= count;
            }
            first_of_parts.push_back(firsts.back());
        }
        num_tokens_ = firsts.back() - num_single;
        if (num_tokens_ > 0) {
            first = Tensor<size_t>({firsts.size()}, firsts).template to<D>();
            this->parts = Tensor<size_t>({first_of_parts.size()}, first_of_parts).template to<D>();
            this->first_groups = Tensor<size_t>({first_groups.size()}, first_groups).template to<D>();
        }
    }

    size_t size() const { return num_tokens_ > 0 ? first.size() - 1 : 0; }
    size_t num_parts() const { return num_tokens_ > 0 ? parts.size() - 1 : 0; }
    size_t num_tokens() const { return num_tokens_; }

    /**
     * @brief Whether these can be groups of this many new tokens
     */
    bool fit(const size_t num_tokens) const { return num_tokens_ == 0 || num_single_ + num_tokens_ == num_tokens; }
};

/**
 * @brief What attention needs of new tokens, which can belong to different texts
 *
 * The first ones are each the only new token of their text. After them, there can be groups of neighbors in the same
 * text, like the parts of a prompt.
 */
template <std::floating_point T, Device D>
struct TokenHeads {
    Tensor<T, D> queries; //< (tokens, heads, head_size)
    Tensor<T, D> keys;    //< (tokens, key_value_heads, head_size)
    Tensor<T, D> values;  //< The same
    Tensor<T, D> query_weight;
    Tensor<T, D> key_weight;
    T eps;
    Tensor<T, D> cos; //< (tokens, head_size / 2)
    Tensor<T, D> sin;
    Tensor<size_t, D> position; //< Of each token in its text, as (tokens)
    Tensor<size_t, D> place;    //< Of its text in the cache, as (tokens)
    TokenGroups<D> groups = {};
};

/**
 * @brief Attention for new tokens: normalize and rotate their queries and keys, put their keys and values into the
 *        cache, and collect the values of all tokens of the same text up to each one
 *
 * On the GPU, this is one kernel for the single tokens, and two for the groups. They know the positions only when
 * they run, so a CudaGraph works for all of them. This is only possible for float, for heads with 128 or 256 elements,
 * and if an even number of queries shares each key.
 *
 * @param cached_keys, cached_values (places, key_value_heads, context_size, head_size)
 * @return (tokens, heads, head_size)
 */
template <std::floating_point To, std::floating_point T, Device D>
Tensor<To, D> attend_with_cache(const TokenHeads<T, D> &token, Tensor<To, D> cached_keys, Tensor<To, D> cached_values) {
    check_no_grad("attend_with_cache");
    const extent_type heads = token.queries.extents();
    const extent_type shared = token.keys.extents();
    if (heads.size() != 3 || shared.size() != 3 || heads[0] != shared[0] || heads[2] == 0 || heads[2] % 2 != 0 ||
        shared[2] != heads[2] || shared[1] == 0 || heads[1] % shared[1] != 0) {
        throw std::invalid_argument("attend_with_cache: the queries and keys need the same even head size, and the "
                                    "number of queries has to be a multiple of the number of keys");
    }
    const size_t tokens = heads[0];
    const size_t n = heads[2];
    const extent_type weights = {n};
    const extent_type half = {tokens, n / 2};
    if (token.values.extents() != shared || token.query_weight.extents() != weights ||
        token.key_weight.extents() != weights || token.cos.extents() != half || token.sin.extents() != half ||
        token.position.extents() != extent_type{tokens} || token.place.extents() != extent_type{tokens} ||
        !token.groups.fit(tokens) || cached_keys.rank() != 4 ||
        cached_keys.extents() != extent_type{cached_keys.extents(0), shared[1], cached_keys.extents(2), n} ||
        cached_values.extents() != cached_keys.extents()) {
        throw std::invalid_argument("attend_with_cache: the extents don't fit together");
    }

    if constexpr (D == Device::CPU) {
        const Tensor<To> out(heads);
        const auto attend = [&](const size_t first, const size_t count) {
            const Range group = {first, first + count};
            const Range all_elements = {0, n};
            const auto rotate = [&](const Tensor<T> &x, const Tensor<T> &weight) {
                const auto rows = x.slice({group}).transpose(0, 1); // (heads, count, head_size)
                return rms_norm_and_rotate_to<To>(rows, weight, token.eps, token.cos.slice({group}),
                                                  token.sin.slice({group}));
            };
            const auto position = token.position.slice({group});
            auto keys = cached_keys.select(0, token.place.at(first));
            auto values = cached_values.select(0, token.place.at(first));
            keys.index_copy(1, position, rotate(token.keys, token.key_weight));
            values.index_copy(1, position, copy_to<To>(token.values.slice({group}).transpose(0, 1)));

            const size_t before = position.at(0);
            const size_t shared_by = heads[1] / shared[1];
            const Dims<Range> used = {{0, shared[1]}, {0, before + count}, all_elements};
            const auto queries = rotate(token.queries, token.query_weight).view({shared[1], shared_by * count, n});
            const auto scores = matmul(queries, keys.slice(used).mT());
            const auto shares = masked_softmax_to<To>(scores.view({shared[1], shared_by, count, before + count}),
                                                      std::sqrt(static_cast<T>(n)), make_mask<T>(count, before));
            const auto collected =
                matmul(shares.view({shared[1], shared_by * count, before + count}), values.slice(used));
            out.slice({group}).copy_from(collected.view({heads[1], count, n}).transpose(0, 1).template to<To>());
        };
        const size_t num_single = tokens - token.groups.num_tokens();
        for (size_t i = 0; i < num_single; ++i) {
            attend(i, 1);
        }
        for (size_t i = 0; i < token.groups.size(); ++i) {
            const size_t first = token.groups.first.at(i);
            attend(first, token.groups.first.at(i + 1) - first);
        }
        return out;
    } else {
        if ((n != 128 && n != 256) || heads[1] / shared[1] % lofi::ATTENTION_QUERIES != 0) {
            throw std::invalid_argument(
                "attend_with_cache: there are only kernels for heads with 128 or 256 elements, and an "
                "even number of queries for each key");
        }
        const auto indexes = [](const Tensor<size_t, D> &x) {
            return static_cast<const size_t *>(aligned_pointer(x.elements()));
        };
        const auto out = Tensor<To, D>::empty(heads);
        const auto [queries, query_distance] = aligned_heads(token.queries.elements());
        const auto [keys, key_distance] = aligned_heads(token.keys.elements());
        const auto [values, value_distance] = aligned_heads(token.values.elements());
        if (key_distance != value_distance) {
            throw std::invalid_argument("attend_with_cache: the keys and values need the same strides");
        }
        const lofi::NewTokens<T, To> new_tokens{.queries = queries,
                                                .keys = keys,
                                                .values = values,
                                                .query_weight = aligned_pointer(token.query_weight.elements()),
                                                .key_weight = aligned_pointer(token.key_weight.elements()),
                                                .eps = token.eps,
                                                .cos = aligned_pointer(token.cos.elements()),
                                                .sin = aligned_pointer(token.sin.elements()),
                                                .position = indexes(token.position),
                                                .place = indexes(token.place),
                                                .groups =
                                                    token.groups.size() > 0 ? indexes(token.groups.first) : nullptr,
                                                .cached_keys = aligned_pointer(cached_keys.elements()),
                                                .cached_values = aligned_pointer(cached_values.elements()),
                                                .num_places = cached_keys.extents(0),
                                                .context_size = cached_keys.extents(2),
                                                .heads = heads[1],
                                                .key_value_heads = shared[1],
                                                .query_distance = query_distance,
                                                .key_value_distance = key_distance};
        const auto attend = [&]<size_t N>(std::integral_constant<size_t, N>) {
            attend_with_cache<N>(out.elements(), new_tokens, tokens, tokens - token.groups.num_tokens(),
                                 token.groups.size());
        };
        if (n == 128) {
            attend(std::integral_constant<size_t, 128>{});
        } else {
            attend(std::integral_constant<size_t, 256>{});
        }
        return out;
    }
}

/**
 * @brief What linear attention needs of new tokens, which can belong to different texts like in TokenHeads
 */
template <std::floating_point T, Device D>
struct LinearTokens {
    Tensor<T, D> queries_keys_values; //< (tokens, channels), with key_heads, key_heads and value_heads heads
    size_t key_heads;                 //< Also the number of heads with queries
    size_t head_size;
    Tensor<T, D> mix;       //< (channels, k): how much of the last k tokens each channel gets, the new one last
    Tensor<T, D> decay;     //< (tokens, value_heads), before softplus
    Tensor<T, D> step;      //< (tokens, value_heads), before the sigmoid
    Tensor<T, D> rate;      //< (value_heads)
    Tensor<T, D> rate_bias; //< (value_heads)
    Tensor<size_t, D> position;
    Tensor<size_t, D> place;
    TokenGroups<D> groups = {};
};

/**
 * @brief What linear attention knows about each text. The size doesn't depend on the length of the text.
 */
template <std::floating_point T, Device D>
struct LinearMemory {
    Tensor<T, D> matrices; //< (places, value_heads, head_size, head_size). A key times this is about its value.
    /**
     * @brief (places, k, channels): the last tokens, which are mixed with the next ones
     *
     * The token at position i is in row i % k. A new token replaces the only one that it doesn't need.
     */
    Tensor<T, D> recent;

    LinearMemory() = default;

    LinearMemory(const size_t num_places, const size_t key_heads, const size_t value_heads, const size_t head_size,
                 const size_t mixed_tokens)
        : matrices({num_places, value_heads, head_size, head_size}),
          recent({num_places, mixed_tokens, (2 * key_heads + value_heads) * head_size}) {}
};

/**
 * @brief Linear attention with the gated delta rule (https://arxiv.org/abs/2412.06464) for new tokens
 *
 * Attention compares a query with the keys of all tokens before it. Here, each head instead has a matrix M that stores
 * all keys and values so far. A new token first changes it, so that its own key gives its value, and then reads it:
 *
 *     M = decay * M
 *     M = M + step * key^T @ (value - key @ M)
 *     out = query @ M
 *
 * @tparam InProducts The GPU can round the inputs of products of matrices to this type, if a text has several new
 *         tokens. The matrix of a head stays T.
 * @return (tokens, value_heads, head_size)
 */
template <typename InProducts = float, std::floating_point T, Device D>
Tensor<T, D> linear_attention(const LinearTokens<T, D> &token, const LinearMemory<T, D> &memory) {
    check_no_grad("linear_attention");
    const size_t n = token.head_size;
    const size_t key_heads = token.key_heads;
    const extent_type all = token.queries_keys_values.extents();
    const size_t tokens = token.position.size();
    const size_t value_heads = token.rate.size();
    if (n == 0 || key_heads == 0 || value_heads == 0 || value_heads % key_heads != 0 || token.mix.rank() != 2 ||
        token.mix.extents(1) == 0) {
        throw std::invalid_argument(
            "linear_attention: the number of values has to be a multiple of the number of keys");
    }
    const size_t channels = (2 * key_heads + value_heads) * n;
    const size_t mixed_tokens = token.mix.extents(1);
    const extent_type heads = {tokens, value_heads};
    if (all != extent_type{tokens, channels} || token.mix.extents(0) != channels || token.decay.extents() != heads ||
        token.step.extents() != heads || token.rate.rank() != 1 || token.rate_bias.extents() != token.rate.extents() ||
        token.position.rank() != 1 || token.place.extents() != token.position.extents() || !token.groups.fit(tokens) ||
        memory.matrices.rank() != 4 ||
        memory.matrices.extents() != extent_type{memory.matrices.extents(0), value_heads, n, n} ||
        memory.recent.extents() != extent_type{memory.matrices.extents(0), mixed_tokens, channels}) {
        throw std::invalid_argument("linear_attention: the extents don't fit together");
    }

    if constexpr (D == Device::CPU) {
        const Tensor<T> out({tokens, value_heads, n});
        const size_t shared_by = value_heads / key_heads;
        const auto decay = (-token.rate * ((token.decay + token.rate_bias).exp() + T(1)).log()).exp();
        const auto step = T(1) / ((-token.step).exp() + T(1));
        // The rows for one group of neighbors, or for a single token
        const auto attend = [&](const size_t first, const size_t count) {
            auto matrices = memory.matrices.select(0, token.place.at(first));
            auto recent = memory.recent.select(0, token.place.at(first));
            if (token.position.at(first) == 0) { // A new text
                matrices = T(0);
            }

            const size_t before = mixed_tokens - 1;
            const Tensor<T> inputs({before + count, channels});
            const size_t position = token.position.at(first);
            const auto row_of = [&](const size_t i) {
                return recent.slice({{i % mixed_tokens, i % mixed_tokens + 1}});
            };
            for (size_t i = 1; i <= std::min(position, before); ++i) {
                inputs.slice({{before - i, before - i + 1}}).copy_from(row_of(position - i));
            }
            inputs.slice({{before, before + count}})
                .copy_from(token.queries_keys_values.slice({{first, first + count}}));
            for (size_t i = count - std::min(count, mixed_tokens); i < count; ++i) {
                row_of(position + i).copy_from(inputs.slice({{before + i, before + i + 1}}));
            }
            auto mixed = Tensor<T>::zeros({count, channels});
            for (size_t i = 0; i < mixed_tokens; ++i) {
                mixed = mixed + inputs.slice({{i, i + count}}) * token.mix.select(1, i);
            }
            mixed = silu(mixed);

            const auto part = [&](const size_t first_head, const size_t num_heads) {
                return mixed.slice({{0, count}, {first_head * n, (first_head + num_heads) * n}})
                    .view({count, num_heads, n});
            };
            // Keys have the size 1, and queries 1 / sqrt(n)
            const auto normalize = [&](const Tensor<T> &x, const double size) {
                const Tensor<T> weight({n},
                                       std::vector<T>(n, static_cast<T>(size / std::sqrt(static_cast<double>(n)))));
                return rms_norm(x, weight, static_cast<T>(1e-6 / static_cast<double>(n)));
            };
            const auto queries = normalize(part(0, key_heads), 1 / std::sqrt(static_cast<double>(n)));
            const auto keys = normalize(part(key_heads, key_heads), 1);
            const auto values = part(2 * key_heads, value_heads);

            for (size_t i = 0; i < count; ++i) {
                // As (key_heads, shared_by, 1, n), because several heads with values share a key
                const auto row = [&](const Tensor<T> &x) {
                    return x.select(0, i).view({key_heads, 1, 1, n}).broadcast({key_heads, shared_by, 1, n});
                };
                const auto number = [&](const Tensor<T> &x) {
                    return x.select(0, first + i).view({key_heads, shared_by, 1, 1});
                };
                auto m = matrices.view({key_heads, shared_by, n, n});
                const auto key = row(keys);
                const auto faded = m * number(decay);
                const auto missing = values.select(0, i).view({key_heads, shared_by, 1, n}) - matmul(key, faded);
                m.copy_from(faded + key.mT() * (missing * number(step)));
                out.select(0, first + i).copy_from(matmul(row(queries), m).view({value_heads, n}));
            }
        };
        const size_t num_single = tokens - token.groups.num_tokens();
        for (size_t i = 0; i < num_single; ++i) {
            attend(i, 1);
        }
        for (size_t i = 0; i < token.groups.num_parts(); ++i) {
            const size_t first = token.groups.parts.at(i);
            attend(first, token.groups.parts.at(i + 1) - first);
        }
        return out;
    } else {
        if (n != lofi::LINEAR_HEAD_SIZE || mixed_tokens != lofi::MIXED_TOKENS) {
            throw std::invalid_argument("linear_attention: there is only a kernel for heads with 128 elements, and for "
                                        "4 mixed tokens");
        }
        const size_t distance = tokens > 1 ? static_cast<size_t>(token.queries_keys_values.layout().strides(0)) : 0;
        // The first number of each token, if the numbers of a token have no gaps
        const auto first = [&](const Tensor<T, D> &x) {
            const auto &strides = x.layout().strides();
            if ((x.extents(1) > 1 && strides[1] != 1) ||
                (tokens > 1 && (strides[0] < 0 || static_cast<size_t>(strides[0]) != distance))) {
                throw std::invalid_argument("linear_attention: needs tokens with the same distance everywhere");
            }
            return static_cast<const T *>(x.elements().data + x.layout().offset());
        };
        const auto indexes = [](const Tensor<size_t, D> &x) {
            return static_cast<const size_t *>(aligned_pointer(x.elements()));
        };
        const bool has_parts = token.groups.num_parts() > 0;
        const auto out = Tensor<T, D>::empty({tokens, value_heads, n});
        linear_attention<InProducts>(
            out.elements(),
            lofi::NewLinearTokens<T>{.queries_keys_values = first(token.queries_keys_values),
                                     .decay = first(token.decay),
                                     .step = first(token.step),
                                     .distance = distance,
                                     .mix = aligned_pointer(token.mix.elements()),
                                     .rate = aligned_pointer(token.rate.elements()),
                                     .rate_bias = aligned_pointer(token.rate_bias.elements()),
                                     .position = indexes(token.position),
                                     .place = indexes(token.place),
                                     .parts = has_parts ? indexes(token.groups.parts) : nullptr,
                                     .groups = has_parts ? indexes(token.groups.first) : nullptr,
                                     .first_groups = has_parts ? indexes(token.groups.first_groups) : nullptr,
                                     .matrices = aligned_pointer(memory.matrices.elements()),
                                     .recent = aligned_pointer(memory.recent.elements()),
                                     .num_places = memory.matrices.extents(0),
                                     .key_heads = key_heads,
                                     .value_heads = value_heads},
            tokens - token.groups.num_tokens(), token.groups.num_parts(), token.groups.size());
        return out;
    }
}
