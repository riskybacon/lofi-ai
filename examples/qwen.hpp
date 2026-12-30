/**
 * @brief Qwen3 (https://arxiv.org/abs/2505.09388) and Qwen3.5 to 3.8, language models with open weights
 *
 * It is built like the GPT in gpt.hpp, with these differences:
 *
 * - Positions aren't added to the tokens. Instead, attention rotates the queries and keys by angles that depend on the
 *   position, so that their product depends on the distance between two tokens.
 * - Several heads with queries share a head with keys and values, which makes the cache for these smaller.
 * - RmsNorm replaces LayerNorm, also for the queries and keys, and no layer has a bias.
 * - The layers after attention multiply their channels with others, see QwenMlp.
 * - The table of the embeddings is also the weight of the last layer, except in large models.
 *
 * Since Qwen3.5, three of four layers have linear attention instead, see QwenLinearAttention. Images aren't supported.
 */
#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <tuple>
#include <vector>

#include <lofi/fused.hpp>
#include <lofi/json.hpp>
#include <lofi/nn.hpp>
#include <lofi/safetensors.hpp>

struct QwenConfig {
    size_t vocab_size;
    size_t channels;
    size_t mlp_channels;
    size_t layers;
    size_t heads;           //< With queries
    size_t key_value_heads; //< With keys and values
    size_t head_size;
    size_t rotated_size;  //< Only this many numbers of a head tell attention where a token is
    double rotation_base; //< The slowest rotation takes about 2 pi times this many tokens
    double norm_eps;
    bool ties_embeddings;   //< Whether their table is also the weight of the last layer
    std::string name;       //< What the names of all weights start with
    bool has_gates = false; //< Whether attention decides how much of its result is used
    bool adds_one = false;  //< Whether 1 has to be added to the weights of norms

    // For linear attention
    std::vector<bool> is_linear; //< Which layers have it
    size_t linear_key_heads = 0;
    size_t linear_value_heads = 0;
    size_t linear_head_size = 0;
    size_t mixed_tokens = 0; //< How many tokens it mixes before anything else

    /**
     * @brief Read config.json of a model from Hugging Face
     */
    static QwenConfig read(const std::filesystem::path &path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::format("`{}`: can't open the file", path.string()));
        }
        const Json all = Json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
        const bool is_new = all["model_type"].string() == "qwen3_5";
        const Json &json = is_new ? all["text_config"] : all;
        const auto is_supported = [&] {
            if (json["attention_bias"].boolean() || json["hidden_act"].string() != "silu") {
                return false;
            }
            return is_new ? json["rope_parameters"]["rope_type"].string() == "default" &&
                                json["linear_key_head_dim"].size_value() == json["linear_value_head_dim"].size_value()
                          : json["model_type"].string() == "qwen3" && json["rope_scaling"].is_null() &&
                                !json["use_sliding_window"].boolean();
        };
        if (!is_supported()) {
            throw std::runtime_error(std::format("`{}`: this kind of model isn't supported", path.string()));
        }
        QwenConfig out = {
            .vocab_size = json["vocab_size"].size_value(),
            .channels = json["hidden_size"].size_value(),
            .mlp_channels = json["intermediate_size"].size_value(),
            .layers = json["num_hidden_layers"].size_value(),
            .heads = json["num_attention_heads"].size_value(),
            .key_value_heads = json["num_key_value_heads"].size_value(),
            .head_size = json["head_dim"].size_value(),
            .rotated_size = json["head_dim"].size_value(),
            .rotation_base = (is_new ? json["rope_parameters"] : json)["rope_theta"].number(),
            .norm_eps = json["rms_norm_eps"].number(),
            .ties_embeddings = all["tie_word_embeddings"].boolean(),
            .name = is_new ? "model.language_model" : "model",
            .is_linear = std::vector<bool>(json["num_hidden_layers"].size_value()),
        };
        if (is_new) {
            out.rotated_size = static_cast<size_t>(static_cast<double>(out.head_size) *
                                                   json["rope_parameters"]["partial_rotary_factor"].number());
            out.has_gates = json["attn_output_gate"].boolean();
            out.adds_one = true;
            const auto &types = json["layer_types"].array();
            if (types.size() != out.layers) {
                throw std::runtime_error(std::format("`{}`: needs a type for each layer", path.string()));
            }
            for (size_t i = 0; i < types.size(); ++i) {
                out.is_linear[i] = types[i].string() == "linear_attention";
            }
            out.linear_key_heads = json["linear_num_key_heads"].size_value();
            out.linear_value_heads = json["linear_num_value_heads"].size_value();
            out.linear_head_size = json["linear_key_head_dim"].size_value();
            out.mixed_tokens = json["linear_conv_kernel_dim"].size_value();
        }
        if (out.key_value_heads == 0 || out.heads % out.key_value_heads != 0 || out.head_size % 2 != 0 ||
            out.rotated_size % 2 != 0) {
            throw std::runtime_error(std::format("`{}`: these numbers of heads don't fit", path.string()));
        }
        return out;
    }
};

/**
 * @brief Gives layers their weights from a file, on the right device and with the right type
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
class QwenWeights {
    const SafetensorsFolder &files_;
    bool adds_one_;

  public:
    QwenWeights(const QwenConfig &config, const SafetensorsFolder &files) : files_(files), adds_one_(config.adds_one) {}

    template <std::floating_point To>
    Tensor<To, D> read(const std::string &name, const extent_type &extents) const {
        no_grad ng_;
        const auto convert = [&](const auto &values) {
            if (values.extents() != extents) {
                throw std::runtime_error(std::format("`{}` has other extents than config.json says", name));
            }
            return values.template to<D>().template to<To>();
        };
        if constexpr (std::same_as<To, float>) { // A few small ones aren't in BF16
            if (files_.type(name) == "F32") {
                return convert(files_.read<float>(name));
            }
        }
        return convert(files_.read<std::bfloat16_t>(name));
    }

    Linear<T, D, InProducts, InProducts> linear(const std::string &name, const size_t in, const size_t out) const {
        no_grad ng_;
        // PyTorch stores the transposed matrix. BLAS and our kernels can read that, so it doesn't have to be copied.
        return Linear<T, D, InProducts, InProducts>(read<InProducts>(name + ".weight", {out, in}).mT());
    }

    /**
     * @brief Several layers with the same input as one, whose output has first all channels of the first one
     *
     * One large matrix product is faster than several small ones.
     *
     * @param parts The names, and how many channels each one gives
     */
    Linear<T, D, InProducts, InProducts> joined(const std::vector<std::pair<std::string, size_t>> &parts,
                                                const size_t in) const {
        no_grad ng_;
        size_t out = 0;
        for (const auto &[name, channels] : parts) {
            out += channels;
        }
        Tensor<InProducts, D> weight({out, in});
        size_t first = 0;
        for (const auto &[name, channels] : parts) {
            weight.slice({{first, first + channels}, {0, in}})
                .copy_from(read<InProducts>(name + ".weight", {channels, in}));
            first += channels;
        }
        return Linear<T, D, InProducts, InProducts>(weight.mT());
    }

    /**
     * @brief The first layer of attention: the queries, keys and values of all heads, and then the gates if there are
     * any
     */
    Linear<T, D, InProducts, InProducts> heads(const QwenConfig &config, const std::string &name) const {
        no_grad ng_;
        const size_t n = config.head_size;
        const size_t in = config.channels;
        const size_t num_shared = config.key_value_heads;
        const size_t with_gate = config.has_gates ? 2 : 1;
        // In the file, the gate of a head comes right after its queries
        const auto queries = read<InProducts>(name + ".q_proj.weight", {config.heads * with_gate * n, in});
        const auto keys = read<InProducts>(name + ".k_proj.weight", {num_shared * n, in});
        const auto values = read<InProducts>(name + ".v_proj.weight", {num_shared * n, in});
        Tensor<InProducts, D> weight({(config.heads * with_gate + 2 * num_shared) * n, in});
        const auto rows = [n](const Tensor<InProducts, D> &x, const size_t i) {
            return x.slice({{i * n, (i + 1) * n}});
        };
        for (size_t i = 0; i < config.heads; ++i) {
            rows(weight, i).copy_from(pair_rotated(rows(queries, i * with_gate), config.rotated_size));
            if (config.has_gates) {
                rows(weight, config.heads + 2 * num_shared + i).copy_from(rows(queries, 2 * i + 1));
            }
        }
        for (size_t i = 0; i < num_shared; ++i) {
            rows(weight, config.heads + i).copy_from(pair_rotated(rows(keys, i), config.rotated_size));
            rows(weight, config.heads + num_shared + i).copy_from(rows(values, i));
        }
        return Linear<T, D, InProducts, InProducts>(weight.mT());
    }

    /**
     * @brief Put the rows of a head into the order that rotate() needs
     *
     * If only the first numbers of a head are rotated, a model pairs number i of the first half of those with number i
     * of the second half. rotate() pairs the halves of the whole head. Attention gives the same result in any order, if
     * it is the same for queries and keys.
     */
    template <std::floating_point To>
    static Tensor<To, D> pair_rotated(const Tensor<To, D> &x, const size_t rotated_size) {
        const size_t half = x.extents(0) / 2;
        const size_t pairs = rotated_size / 2;
        if (pairs == half) {
            return x;
        }
        const auto out = x.copy();
        const auto move = [&](const Range &to, const Range &from) { out.slice({to}).copy_from(x.slice({from})); };
        move({pairs, half}, {2 * pairs, half + pairs});
        move({half, half + pairs}, {pairs, 2 * pairs});
        return out;
    }

    /**
     * @brief The norm for the queries or keys of a head
     */
    RmsNorm<T, D> head_norm(const std::string &name, const QwenConfig &config) const {
        no_grad ng_;
        auto out = norm(name, config.head_size, config.norm_eps);
        out.weight = pair_rotated(out.weight, config.rotated_size);
        return out;
    }

    RmsNorm<T, D> norm(const std::string &name, const size_t channels, const double eps) const {
        no_grad ng_;
        const auto weight = read<T>(name + ".weight", {channels});
        return RmsNorm<T, D>(adds_one_ ? weight + T(1) : weight, static_cast<T>(eps));
    }

    Embedding<T, D, InProducts> embedding(const std::string &name, const size_t tokens, const size_t channels) const {
        return Embedding<T, D, InProducts>(read<InProducts>(name + ".weight", {tokens, channels}));
    }
};

/**
 * @brief What attention needs to know about the positions of the tokens
 */
template <std::floating_point T, Device D>
struct QwenPositions {
    Tensor<T, D> cos;       //< The rotation for each token, as (tokens, head_size / 2)
    Tensor<T, D> sin;       //< The same
    Tensor<T, D> mask = {}; //< Only without a cache, see make_mask()

    // Only for a cache
    Tensor<size_t, D> position = {}; //< Of each token in its text
    Tensor<size_t, D> place = {};    //< Of its text in the cache
    TokenGroups<D> groups = {};      //< Which tokens are neighbors in the same text
};

/**
 * @brief Only the rotations, for the first positions of a text
 */
template <std::floating_point T, Device D>
QwenPositions<T, D> make_rotations(const QwenConfig &config, const size_t num_tokens) {
    no_grad ng_;
    Tensor<T> cos({num_tokens, config.head_size / 2});
    Tensor<T> sin({num_tokens, config.head_size / 2});
    for (size_t i = 0; i < num_tokens; ++i) {
        for (size_t j = 0; j < config.head_size / 2; ++j) {
            const double exponent = 2 * static_cast<double>(j) / static_cast<double>(config.rotated_size);
            const bool is_rotated = 2 * j < config.rotated_size;
            const double angle = is_rotated ? static_cast<double>(i) * std::pow(config.rotation_base, -exponent) : 0;
            cos.at(i, j) = static_cast<T>(std::cos(angle));
            sin.at(i, j) = static_cast<T>(std::sin(angle));
        }
    }
    return {.cos = cos.template to<D>(), .sin = sin.template to<D>()};
}

/**
 * @brief The keys and values of all tokens so far, for one layer, so that new tokens don't compute them again
 *
 * Both are (places, key_value_heads, context_size, head_size), with a place for each text. The size doesn't change,
 * because a CudaGraph needs that. A layer with linear attention has a memory instead, which is smaller for long texts.
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenCache {
    Tensor<InProducts, D> keys = {};
    Tensor<InProducts, D> values = {};
    LinearMemory<T, D> memory = {};

    QwenCache(const QwenConfig &config, const size_t layer, const size_t num_places, const size_t context_size) {
        if (config.is_linear[layer]) {
            memory = LinearMemory<T, D>(num_places, config.linear_key_heads, config.linear_value_heads,
                                        config.linear_head_size, config.mixed_tokens);
        } else {
            keys = Tensor<InProducts, D>({num_places, config.key_value_heads, context_size, config.head_size});
            values = Tensor<InProducts, D>(keys.extents());
        }
    }
};

/**
 * @brief Like CausalSelfAttention, but it also knows the distance between tokens, and heads share keys and values
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenAttention : Module {
    size_t heads;
    size_t key_value_heads;
    size_t head_size;
    size_t rotated_size;
    bool has_gates;
    Linear<T, D, InProducts, InProducts> queries_keys_values; //< And the gates, if there are any
    RmsNorm<T, D> query_norm;
    RmsNorm<T, D> key_norm;
    Linear<T, D, InProducts, InProducts> projection;

    QwenAttention(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights, const std::string &name)
        : heads(config.heads), key_value_heads(config.key_value_heads), head_size(config.head_size),
          rotated_size(config.rotated_size), has_gates(config.has_gates),
          queries_keys_values(weights.heads(config, name)), query_norm(weights.head_norm(name + ".q_norm", config)),
          key_norm(weights.head_norm(name + ".k_norm", config)),
          projection(weights.linear(name + ".o_proj", heads * head_size, config.channels)) {}

    /**
     * Only possible inside of no_grad, because it uses operations from lofi/fused.hpp.
     *
     * @param before Is added to the result
     * @param x (batch, tokens, channels), after the norm. Can be RmsNormed, so that the first products compute it.
     * @param next_norm Comes after this. The result contains it, see RmsNormed.
     * @param cache Gets the keys and values of these tokens, and has those of the tokens before them. Then the batch
     *        size is 1, but the tokens can belong to different texts. Without it, each text starts with these tokens.
     */
    RmsNormed<T, D> operator()(const Tensor<T, D> &before, const ProductInput<InProducts, D> auto &x,
                               const QwenPositions<T, D> &positions, const RmsNorm<T, D> &next_norm,
                               QwenCache<T, D, InProducts> *cache = nullptr) const {
        const auto [all] = matmul_each(x, queries_keys_values.weight);
        const auto new_heads = divide_heads(all);
        const auto collected =
            (cache ? collect_with_cache(new_heads, positions, *cache) : collect(new_heads, positions))
                .view({x.extents(0), x.extents(1), heads * head_size});
        return matmul_add_normed(has_gates ? sigmoid_multiply_to<InProducts>(gates(all), collected) : collected,
                                 projection.weight, before, next_norm.weight, next_norm.eps);
    }

    /**
     * @brief How much of each number that attention has collected is used, before the sigmoid
     */
    Tensor<T, D> gates(const Tensor<T, D> &all) const {
        const size_t first = (heads + 2 * key_value_heads) * head_size;
        return all.slice({{0, all.extents(0)}, {0, all.extents(1)}, {first, first + heads * head_size}});
    }

    /**
     * @brief The queries, keys and values in the output of queries_keys_values, each as (batch, tokens, channels)
     */
    std::array<Tensor<T, D>, 3> divide_heads(const Tensor<T, D> &all) const {
        const auto part = [&](const size_t first, const size_t num_heads) {
            return all.slice(
                {{0, all.extents(0)}, {0, all.extents(1)}, {first * head_size, (first + num_heads) * head_size}});
        };
        return {part(0, heads), part(heads, key_value_heads), part(heads + key_value_heads, key_value_heads)};
    }

  private:
    /**
     * @brief What each token collects from the values of the tokens before it
     *
     * @param new_heads The queries, keys and values, as (batch, tokens, heads * head_size)
     */
    Tensor<InProducts, D> collect(const std::array<Tensor<T, D>, 3> &new_heads,
                                  const QwenPositions<T, D> &positions) const {
        const size_t batch = new_heads[0].extents(0);
        const size_t tokens = new_heads[0].extents(1);
        const size_t shared_by = heads / key_value_heads;

        // (batch, heads, tokens, head_size)
        const auto divide = [&](const Tensor<T, D> &all, const size_t num_heads) {
            return all.view({batch, tokens, num_heads, head_size}).transpose(1, 2);
        };
        const auto norm_and_rotate = [&](const Tensor<T, D> &x, const RmsNorm<T, D> &norm) {
            return rms_norm_and_rotate_to<InProducts>(x, norm.weight, norm.eps, positions.cos, positions.sin);
        };
        const auto q = norm_and_rotate(divide(new_heads[0], heads), query_norm);
        const auto k = norm_and_rotate(divide(new_heads[1], key_value_heads), key_norm);
        const auto v = copy_to<InProducts>(divide(new_heads[2], key_value_heads));

        // Queries that share keys are rows of the same matrix, so that a product needs only one kernel for all heads
        const size_t rows = shared_by * tokens;
        const auto scores = matmul(q.view({batch, key_value_heads, rows, head_size}), k.mT());
        const auto shares =
            masked_softmax_to<InProducts>(scores.view({batch, key_value_heads, shared_by, tokens, tokens}),
                                          std::sqrt(static_cast<T>(head_size)), positions.mask);
        const auto collected = matmul(shares.view({batch, key_value_heads, rows, tokens}), v);
        return copy_to<InProducts>(collected.view({batch, heads, tokens, head_size}).transpose(1, 2));
    }

    /**
     * @brief The same with a cache, which is faster and needs no mask
     */
    Tensor<InProducts, D> collect_with_cache(const std::array<Tensor<T, D>, 3> &new_heads,
                                             const QwenPositions<T, D> &positions,
                                             QwenCache<T, D, InProducts> &cache) const {
        const auto divide = [&](const Tensor<T, D> &all, const size_t num_heads) {
            return all.view({positions.position.size(), num_heads, head_size});
        };
        const TokenHeads<T, D> token{.queries = divide(new_heads[0], heads),
                                     .keys = divide(new_heads[1], key_value_heads),
                                     .values = divide(new_heads[2], key_value_heads),
                                     .query_weight = query_norm.weight,
                                     .key_weight = key_norm.weight,
                                     .eps = query_norm.eps,
                                     .cos = positions.cos,
                                     .sin = positions.sin,
                                     .position = positions.position,
                                     .place = positions.place,
                                     .groups = positions.groups};
        return attend_with_cache(token, cache.keys, cache.values);
    }

  public:
    auto members(this auto &self) {
        return std::tie(self.queries_keys_values, self.query_norm, self.key_norm, self.projection);
    }
};

/**
 * @brief Attention that doesn't compare each token with all tokens before it, see linear_attention()
 *
 * It stores what it knows about a text in a few matrices, so a token takes the same time in a long text. Three layers
 * have this for each one with normal attention, which is better at finding details.
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenLinearAttention : Module {
    size_t key_heads;
    size_t value_heads;
    size_t head_size;
    Linear<T, D, InProducts, InProducts> inputs; //< The queries, keys, values, gates, decay and step
    Tensor<T, D> mix;
    Tensor<T, D> rate;
    Tensor<T, D> rate_bias;
    RmsNorm<T, D> norm;
    Linear<T, D, InProducts, InProducts> projection;

    QwenLinearAttention(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights, const std::string &name)
        : key_heads(config.linear_key_heads), value_heads(config.linear_value_heads),
          head_size(config.linear_head_size),
          inputs(weights.joined({{name + ".in_proj_qkv", (2 * key_heads + value_heads) * head_size},
                                 {name + ".in_proj_z", value_heads * head_size},
                                 {name + ".in_proj_a", value_heads},
                                 {name + ".in_proj_b", value_heads}},
                                config.channels)),
          mix(weights
                  .template read<T>(name + ".conv1d.weight",
                                    {(2 * key_heads + value_heads) * head_size, 1, config.mixed_tokens})
                  .squeeze({1})),
          rate(weights.template read<T>(name + ".A_log", {value_heads}).exp()),
          rate_bias(weights.template read<T>(name + ".dt_bias", {value_heads})),
          norm(weights.template read<T>(name + ".norm.weight", {head_size}), static_cast<T>(config.norm_eps)),
          projection(weights.linear(name + ".out_proj", value_heads * head_size, config.channels)) {}

    /**
     * Like QwenAttention, only possible inside of no_grad
     *
     * @param memory For several texts, which can continue later. Without it, x has to be the start of each text.
     */
    RmsNormed<T, D> operator()(const Tensor<T, D> &before, const ProductInput<InProducts, D> auto &x,
                               const QwenPositions<T, D> &positions, const RmsNorm<T, D> &next_norm,
                               const LinearMemory<T, D> *memory = nullptr) const {
        const auto [all] = matmul_each(x, inputs.weight);
        const auto collected = collect(all, positions, memory ? *memory : make_memory(x.extents(0)));
        const auto normed = norm(collected).view({x.extents(0), x.extents(1), value_heads * head_size});
        return matmul_add_normed(silu_multiply_to<InProducts>(gates(all), normed), projection.weight, before,
                                 next_norm.weight, next_norm.eps);
    }

    LinearMemory<T, D> make_memory(const size_t num_places) const {
        return {num_places, key_heads, value_heads, head_size, mix.extents(1)};
    }

    /**
     * @brief What each token reads from the memory, as (tokens, value_heads, head_size)
     */
    Tensor<T, D> collect(const Tensor<T, D> &all, const QwenPositions<T, D> &positions,
                         const LinearMemory<T, D> &memory) const {
        const size_t tokens = positions.position.size();
        const auto rows = all.view({tokens, all.extents(2)});
        const auto part = [&](const size_t first, const size_t count) {
            return rows.slice({{0, tokens}, {first, first + count}});
        };
        const size_t channels = (2 * key_heads + value_heads) * head_size;
        const size_t numbers = channels + value_heads * head_size; // After the gates
        return linear_attention<InProducts>(LinearTokens<T, D>{.queries_keys_values = part(0, channels),
                                                               .key_heads = key_heads,
                                                               .head_size = head_size,
                                                               .mix = mix,
                                                               .decay = part(numbers, value_heads),
                                                               .step = part(numbers + value_heads, value_heads),
                                                               .rate = rate,
                                                               .rate_bias = rate_bias,
                                                               .position = positions.position,
                                                               .place = positions.place,
                                                               .groups = positions.groups},
                                            memory);
    }

    Tensor<T, D> gates(const Tensor<T, D> &all) const {
        const size_t first = (2 * key_heads + value_heads) * head_size;
        return all.slice({{0, all.extents(0)}, {0, all.extents(1)}, {first, first + value_heads * head_size}});
    }

    auto members(this auto &self) {
        return std::tie(self.inputs, self.mix, self.rate, self.rate_bias, self.norm, self.projection);
    }
};

/**
 * @brief Each token works on its own. Half of the channels decide how much of the others is used.
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenMlp : Module {
    Linear<T, D, InProducts, InProducts> gate_and_expand;
    Linear<T, D, InProducts, InProducts> shrink;

    QwenMlp(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights, const std::string &name)
        : gate_and_expand(weights.joined(
              {{name + ".gate_proj", config.mlp_channels}, {name + ".up_proj", config.mlp_channels}}, config.channels)),
          shrink(weights.linear(name + ".down_proj", config.mlp_channels, config.channels)) {}

    /**
     * @param before Is added to the result
     * @param x After the norm. Can be RmsNormed, so that the first products compute it.
     */
    RmsNormed<T, D> operator()(const Tensor<T, D> &before, const ProductInput<InProducts, D> auto &x,
                               const RmsNorm<T, D> &next_norm) const {
        return matmul_add_normed(gated_matmul_to<InProducts>(x, gate_and_expand.weight), shrink.weight, before,
                                 next_norm.weight, next_norm.eps);
    }

    auto members(this auto &self) { return std::tie(self.gate_and_expand, self.shrink); }
};

template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenBlock : Module {
    RmsNorm<T, D> attention_norm;
    std::optional<QwenAttention<T, D, InProducts>> attention;
    std::optional<QwenLinearAttention<T, D, InProducts>> linear_attention; //< Instead of the other one
    RmsNorm<T, D> mlp_norm;
    QwenMlp<T, D, InProducts> mlp;

    QwenBlock(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights, const std::string &name,
              const bool is_linear)
        : attention_norm(weights.norm(name + ".input_layernorm", config.channels, config.norm_eps)),
          mlp_norm(weights.norm(name + ".post_attention_layernorm", config.channels, config.norm_eps)),
          mlp(config, weights, name + ".mlp") {
        if (is_linear) {
            linear_attention.emplace(config, weights, name + ".linear_attn");
        } else {
            attention.emplace(config, weights, name + ".self_attn");
        }
    }

    /**
     * @param x What the last block has returned
     * @param next_norm The norm that comes after this block. Knowing it here saves a kernel.
     */
    RmsNormed<T, D> operator()(const RmsNormed<T, D> &x, const QwenPositions<T, D> &positions,
                               const RmsNorm<T, D> &next_norm, QwenCache<T, D, InProducts> *cache = nullptr) const {
        const auto h = attention ? (*attention)(x.x, x, positions, mlp_norm, cache)
                                 : (*linear_attention)(x.x, x, positions, mlp_norm, cache ? &cache->memory : nullptr);
        return mlp(h.x, h, next_norm);
    }

    auto members(this auto &self) {
        return std::tie(self.attention_norm, self.attention, self.linear_attention, self.mlp_norm, self.mlp);
    }
};

/**
 * @tparam InProducts The type for matrix products and for the weights, like std::bfloat16_t. Everything else is in T.
 */
template <std::floating_point T, Device D = Device::CPU, std::floating_point InProducts = T>
struct QwenModel : Module {
    QwenConfig config;
    Embedding<T, D, InProducts> embeddings;
    std::vector<QwenBlock<T, D, InProducts>> blocks;
    RmsNorm<T, D> norm;
    Tensor<InProducts, D> to_logits; //< (channels, vocab_size)

    /**
     * @param folder With config.json and the safetensors files
     */
    explicit QwenModel(const std::filesystem::path &folder)
        : QwenModel(QwenConfig::read(folder / "config.json"), SafetensorsFolder(folder)) {}

    QwenModel(const QwenConfig &config, const SafetensorsFolder &files)
        : QwenModel(config, QwenWeights<T, D, InProducts>(config, files)) {}

    QwenModel(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights)
        : config(config),
          embeddings(weights.embedding(config.name + ".embed_tokens", config.vocab_size, config.channels)),
          norm(weights.norm(config.name + ".norm", config.channels, config.norm_eps)),
          to_logits((config.ties_embeddings
                         ? embeddings.weight
                         : weights.template read<InProducts>("lm_head.weight", {config.vocab_size, config.channels}))
                        .mT()) {
        for (size_t i = 0; i < config.layers; ++i) {
            blocks.emplace_back(config, weights, std::format("{}.layers.{}", config.name, i), config.is_linear[i]);
        }
    }

    /**
     * @brief What the model knows about each token, as (batch, tokens, channels). Only inside of no_grad.
     *
     * @param tokens (batch, tokens)
     */
    Tensor<T, D> operator()(const Tensor<size_t, D> &tokens) const {
        const auto positions = positions_of(tokens.extents(0), tokens.extents(1));
        return norm(run_blocks(tokens, positions, nullptr).x);
    }

    /**
     * @brief The positions of the tokens if every text starts with them, and all of them have the same size
     */
    QwenPositions<T, D> positions_of(const size_t num_texts, const size_t num_tokens) const {
        auto out = make_rotations<T, D>(config, num_tokens);
        out.mask = make_mask<T, D>(num_tokens);
        std::vector<size_t> position;
        std::vector<size_t> place;
        for (size_t i = 0; i < num_texts * num_tokens; ++i) {
            position.push_back(i % num_tokens);
            place.push_back(i / num_tokens);
        }
        const extent_type extents = {position.size()};
        out.position = Tensor<size_t>(extents, position).template to<D>();
        out.place = Tensor<size_t>(extents, place).template to<D>();
        out.groups = TokenGroups<D>(0, std::vector<size_t>(num_texts, num_tokens));
        return out;
    }

    /**
     * @brief The same for tokens that continue a text, for logits(). Only inside of no_grad.
     *
     * @param tokens (1, tokens), which can belong to several texts, see TokenHeads
     * @param caches One for each layer
     */
    Tensor<InProducts, D> operator()(const Tensor<size_t, D> &tokens, const QwenPositions<T, D> &positions,
                                     std::vector<QwenCache<T, D, InProducts>> &caches) const {
        return run_blocks(tokens, positions, caches.data()).template to<InProducts>();
    }

    /**
     * @brief What the last block returns
     *
     * @param caches One for each layer, or nullptr
     */
    RmsNormed<T, D> run_blocks(const Tensor<size_t, D> &tokens, const QwenPositions<T, D> &positions,
                               QwenCache<T, D, InProducts> *caches) const {
        const auto norm_before = [&](const size_t i) -> const auto & {
            return i < blocks.size() ? blocks[i].attention_norm : norm;
        };
        RmsNormed<T, D> h{embeddings(tokens), norm_before(0).weight, norm_before(0).eps};
        for (size_t i = 0; i < blocks.size(); ++i) {
            h = blocks[i](h, positions, norm_before(i + 1), caches ? caches + i : nullptr);
        }
        return h;
    }

    /**
     * @brief How likely each token is to come next, for each row that the model has returned
     *
     * There are many different tokens, so only call this for the rows that are needed.
     */
    template <std::floating_point In>
    Tensor<T, D> logits(const Tensor<In, D> &h) const {
        return matmul(h.template to<InProducts>(), to_logits);
    }

    auto members(this auto &self) { return std::tie(self.embeddings, self.blocks, self.norm, self.to_logits); }
};
