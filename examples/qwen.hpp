/**
 * @brief Qwen3 (https://arxiv.org/abs/2505.09388), a language model with open weights
 *
 * It is built like the GPT in gpt.hpp, with these differences:
 *
 * - Positions aren't added to the tokens. Instead, attention rotates the queries and keys by angles that depend on the
 *   position, so that their product depends on the distance between two tokens.
 * - Several heads with queries share a head with keys and values, which makes the cache for these smaller.
 * - RmsNorm replaces LayerNorm, also for the queries and keys, and no layer has a bias.
 * - The layers after attention multiply their channels with others, see QwenMlp.
 * - The table of the embeddings is also the weight of the last layer.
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
    double rotation_base; //< The slowest rotation takes about 2 pi times this many tokens
    double norm_eps;

    /**
     * @brief Read config.json of a model from Hugging Face
     */
    static QwenConfig read(const std::filesystem::path &path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::format("`{}`: can't open the file", path.string()));
        }
        const Json json = Json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
        if (json["model_type"].string() != "qwen3" || json["attention_bias"].boolean() ||
            !json["rope_scaling"].is_null() || !json["tie_word_embeddings"].boolean() ||
            json["use_sliding_window"].boolean() || json["hidden_act"].string() != "silu") {
            throw std::runtime_error(std::format("`{}`: this kind of model isn't supported", path.string()));
        }
        const QwenConfig out = {
            .vocab_size = json["vocab_size"].size_value(),
            .channels = json["hidden_size"].size_value(),
            .mlp_channels = json["intermediate_size"].size_value(),
            .layers = json["num_hidden_layers"].size_value(),
            .heads = json["num_attention_heads"].size_value(),
            .key_value_heads = json["num_key_value_heads"].size_value(),
            .head_size = json["head_dim"].size_value(),
            .rotation_base = json["rope_theta"].number(),
            .norm_eps = json["rms_norm_eps"].number(),
        };
        if (out.key_value_heads == 0 || out.heads % out.key_value_heads != 0 || out.head_size % 2 != 0) {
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
    const SafetensorsFile &file_;

    template <std::floating_point To>
    Tensor<To, D> read(const std::string &name, const extent_type &extents) const {
        no_grad ng_;
        const auto values = file_.read<std::bfloat16_t>(name);
        if (values.extents() != extents) {
            throw std::runtime_error(std::format("`{}` has other extents than config.json says", name));
        }
        return values.template to<D>().template to<To>();
    }

  public:
    explicit QwenWeights(const SafetensorsFile &file) : file_(file) {}

    Linear<T, D, InProducts, InProducts> linear(const std::string &name, const size_t in, const size_t out) const {
        no_grad ng_;
        // PyTorch stores the transposed matrix. BLAS and our kernels can read that, so it doesn't have to be copied.
        return Linear<T, D, InProducts, InProducts>(read<InProducts>(name + ".weight", {out, in}).mT());
    }

    RmsNorm<T, D> norm(const std::string &name, const size_t channels, const double eps) const {
        return RmsNorm<T, D>(read<T>(name + ".weight", {channels}), static_cast<T>(eps));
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
    Tensor<T, D> cos;              //< The rotation for each token, as (tokens, head_size / 2)
    Tensor<T, D> sin;              //< The same
    Tensor<T, D> mask;             //< (tokens, keys), with 0 where a token may use a key, and -infinity where not
    Tensor<size_t, D> rows;        //< Where the tokens are in the text. Only needed for a cache.
    Tensor<size_t, D> places = {}; //< If each token is the next one of another text: the places of these texts in the
                                   //< cache. The mask isn't used then.
};

/**
 * @brief The rotations for the first positions of a text, without a mask
 */
template <std::floating_point T, Device D>
QwenPositions<T, D> make_rotations(const QwenConfig &config, const size_t num_tokens) {
    no_grad ng_;
    Tensor<T> cos({num_tokens, config.head_size / 2});
    Tensor<T> sin({num_tokens, config.head_size / 2});
    for (size_t i = 0; i < num_tokens; ++i) {
        for (size_t j = 0; j < config.head_size / 2; ++j) {
            const double exponent = 2 * static_cast<double>(j) / static_cast<double>(config.head_size);
            const double angle = static_cast<double>(i) * std::pow(config.rotation_base, -exponent);
            cos.at(i, j) = static_cast<T>(std::cos(angle));
            sin.at(i, j) = static_cast<T>(std::sin(angle));
        }
    }
    return {.cos = cos.template to<D>(), .sin = sin.template to<D>(), .mask = {}, .rows = {}};
}

/**
 * @brief A mask for new tokens after `before` others. Each may use the ones before it and itself.
 */
template <std::floating_point T, Device D>
Tensor<T, D> make_mask(const size_t num_tokens, const size_t before = 0) {
    no_grad ng_;
    const Tensor<T> mask({num_tokens, before + num_tokens});
    for (size_t i = 0; i < num_tokens; ++i) {
        mask.slice({{i, i + 1}, {before + i + 1, before + num_tokens}}) = -std::numeric_limits<T>::infinity();
    }
    return mask.template to<D>();
}

/**
 * @brief The keys and values of all tokens so far, for one layer, so that new tokens don't compute them again
 *
 * Both are (places, key_value_heads, context_size, head_size), with a place for each text. The size doesn't change,
 * because a CudaGraph needs that.
 */
template <Device D, std::floating_point InProducts>
struct QwenCache {
    Tensor<InProducts, D> keys;
    Tensor<InProducts, D> values;

    QwenCache(const QwenConfig &config, const size_t num_places, const size_t context_size)
        : keys({num_places, config.key_value_heads, context_size, config.head_size}), values(keys.extents()) {}

    QwenCache(const Tensor<InProducts, D> &keys, const Tensor<InProducts, D> &values) : keys(keys), values(values) {}

    /**
     * @brief A view of the cache of a single text
     */
    QwenCache place(const size_t i) const { return {keys.slice({{i, i + 1}}), values.slice({{i, i + 1}})}; }
};

/**
 * @brief Like CausalSelfAttention, but it also knows the distance between tokens, and heads share keys and values
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenAttention : Module {
    size_t heads;
    size_t key_value_heads;
    size_t head_size;
    Linear<T, D, InProducts, InProducts> queries;
    Linear<T, D, InProducts, InProducts> keys;
    Linear<T, D, InProducts, InProducts> values;
    RmsNorm<T, D> query_norm;
    RmsNorm<T, D> key_norm;
    Linear<T, D, InProducts, InProducts> projection;

    QwenAttention(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights, const std::string &name)
        : heads(config.heads), key_value_heads(config.key_value_heads), head_size(config.head_size),
          queries(weights.linear(name + ".q_proj", config.channels, heads * head_size)),
          keys(weights.linear(name + ".k_proj", config.channels, key_value_heads * head_size)),
          values(weights.linear(name + ".v_proj", config.channels, key_value_heads * head_size)),
          query_norm(weights.norm(name + ".q_norm", head_size, config.norm_eps)),
          key_norm(weights.norm(name + ".k_norm", head_size, config.norm_eps)),
          projection(weights.linear(name + ".o_proj", heads * head_size, config.channels)) {}

    /**
     * Only possible inside of no_grad, because it uses operations from lofi/fused.hpp.
     *
     * @param before Is added to the result
     * @param x (batch, tokens, channels), after the norm. Can be RmsNormed, so that the first products compute it.
     * @param cache Gets the keys and values of these tokens, and has those of the tokens before them. Without it, the
     *        text starts with these tokens. With it, the batch size is 1.
     */
    Tensor<T, D> operator()(const Tensor<T, D> &before, const ProductInput<InProducts, D> auto &x,
                            const QwenPositions<T, D> &positions, QwenCache<D, InProducts> *cache = nullptr) const {
        const auto new_heads = matmul_each(x, queries.weight, keys.weight, values.weight);
        const auto collected = cache && positions.places.size() > 0 ? collect_for_next(new_heads, positions, *cache)
                                                                    : collect(new_heads, positions, cache);
        return matmul_add(collected.view({x.extents(0), x.extents(1), heads * head_size}), projection.weight, before);
    }

  private:
    /**
     * @brief What each token collects from the values of the tokens before it, for any number of new tokens
     *
     * @param new_heads The queries, keys and values, as (batch, tokens, heads * head_size)
     */
    Tensor<InProducts, D> collect(const std::array<Tensor<T, D>, 3> &new_heads, const QwenPositions<T, D> &positions,
                                  QwenCache<D, InProducts> *cache) const {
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
        const size_t num_keys = positions.mask.extents(1);
        const auto with_earlier = [&](Tensor<InProducts, D> x, Tensor<InProducts, D> *earlier) {
            if (earlier) {
                earlier->index_copy(2, positions.rows, x);
                x = *earlier;
            }
            return x.slice({{0, batch}, {0, key_value_heads}, {0, num_keys}});
        };
        const auto all_keys = with_earlier(k, cache ? &cache->keys : nullptr);
        const auto all_values = with_earlier(v, cache ? &cache->values : nullptr);

        const auto scores = matmul(q.view({batch, key_value_heads, rows, head_size}), all_keys.mT());
        const auto shares =
            masked_softmax_to<InProducts>(scores.view({batch, key_value_heads, shared_by, tokens, num_keys}),
                                          std::sqrt(static_cast<T>(head_size)), positions.mask);
        const auto collected = matmul(shares.view({batch, key_value_heads, rows, num_keys}), all_values);
        return copy_to<InProducts>(collected.view({batch, heads, tokens, head_size}).transpose(1, 2));
    }

    /**
     * @brief The same if each token is the next one of another text, which is faster and needs no mask
     */
    Tensor<InProducts, D> collect_for_next(const std::array<Tensor<T, D>, 3> &new_heads,
                                           const QwenPositions<T, D> &positions,
                                           QwenCache<D, InProducts> &cache) const {
        const auto divide = [&](const Tensor<T, D> &all, const size_t num_heads) {
            return all.view({positions.places.size(), num_heads, head_size});
        };
        const TokenHeads<T, D> token{.queries = divide(new_heads[0], heads),
                                     .keys = divide(new_heads[1], key_value_heads),
                                     .values = divide(new_heads[2], key_value_heads),
                                     .query_weight = query_norm.weight,
                                     .key_weight = key_norm.weight,
                                     .eps = query_norm.eps,
                                     .cos = positions.cos,
                                     .sin = positions.sin,
                                     .position = positions.rows,
                                     .place = positions.places};
        return attend_with_cache(token, cache.keys, cache.values);
    }

  public:
    auto members(this auto &self) {
        return std::tie(self.queries, self.keys, self.values, self.query_norm, self.key_norm, self.projection);
    }
};

/**
 * @brief Each token works on its own. Half of the channels decide how much of the others is used.
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenMlp : Module {
    Linear<T, D, InProducts, InProducts> gate;
    Linear<T, D, InProducts, InProducts> expand;
    Linear<T, D, InProducts, InProducts> shrink;

    QwenMlp(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights, const std::string &name)
        : gate(weights.linear(name + ".gate_proj", config.channels, config.mlp_channels)),
          expand(weights.linear(name + ".up_proj", config.channels, config.mlp_channels)),
          shrink(weights.linear(name + ".down_proj", config.mlp_channels, config.channels)) {}

    /**
     * @param before Is added to the result
     * @param x After the norm. Can be RmsNormed, so that the first products compute it.
     */
    Tensor<T, D> operator()(const Tensor<T, D> &before, const ProductInput<InProducts, D> auto &x) const {
        return matmul_add(gated_matmul_to<InProducts>(x, gate.weight, expand.weight), shrink.weight, before);
    }

    auto members(this auto &self) { return std::tie(self.gate, self.expand, self.shrink); }
};

template <std::floating_point T, Device D, std::floating_point InProducts>
struct QwenBlock : Module {
    RmsNorm<T, D> attention_norm;
    QwenAttention<T, D, InProducts> attention;
    RmsNorm<T, D> mlp_norm;
    QwenMlp<T, D, InProducts> mlp;

    QwenBlock(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights, const std::string &name)
        : attention_norm(weights.norm(name + ".input_layernorm", config.channels, config.norm_eps)),
          attention(config, weights, name + ".self_attn"),
          mlp_norm(weights.norm(name + ".post_attention_layernorm", config.channels, config.norm_eps)),
          mlp(config, weights, name + ".mlp") {}

    Tensor<T, D> operator()(const Tensor<T, D> &x, const QwenPositions<T, D> &positions,
                            QwenCache<D, InProducts> *cache = nullptr) const {
        const auto norm = [](const Tensor<T, D> &x, const RmsNorm<T, D> &norm) {
            return RmsNormed<T, D>{x, norm.weight, norm.eps};
        };
        const auto h = attention(x, norm(x, attention_norm), positions, cache);
        return mlp(h, norm(h, mlp_norm));
    }

    auto members(this auto &self) { return std::tie(self.attention_norm, self.attention, self.mlp_norm, self.mlp); }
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

    /**
     * @param folder With config.json and model.safetensors
     */
    explicit QwenModel(const std::filesystem::path &folder)
        : QwenModel(QwenConfig::read(folder / "config.json"), SafetensorsFile(folder / "model.safetensors")) {}

    QwenModel(const QwenConfig &config, const SafetensorsFile &file)
        : QwenModel(config, QwenWeights<T, D, InProducts>(file)) {}

    QwenModel(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights)
        : config(config), embeddings(weights.embedding("model.embed_tokens", config.vocab_size, config.channels)),
          norm(weights.norm("model.norm", config.channels, config.norm_eps)) {
        for (size_t i = 0; i < config.layers; ++i) {
            blocks.emplace_back(config, weights, std::format("model.layers.{}", i));
        }
    }

    /**
     * @brief What the model knows about each token, as (batch, tokens, channels). Only inside of no_grad.
     *
     * @param tokens (batch, tokens)
     */
    Tensor<T, D> operator()(const Tensor<size_t, D> &tokens) const {
        auto positions = make_rotations<T, D>(config, tokens.extents(1));
        positions.mask = make_mask<T, D>(tokens.extents(1));
        auto h = embeddings(tokens);
        for (const auto &block : blocks) {
            h = block(h, positions);
        }
        return norm(h);
    }

    /**
     * @brief The same for tokens that continue a text, for logits(). Only inside of no_grad.
     *
     * @param tokens (1, tokens), of one text or, with positions.places, the next ones of several texts
     * @param caches One for each layer
     */
    Tensor<InProducts, D> operator()(const Tensor<size_t, D> &tokens, const QwenPositions<T, D> &positions,
                                     std::vector<QwenCache<D, InProducts>> &caches) const {
        auto h = embeddings(tokens);
        for (size_t i = 0; i < blocks.size(); ++i) {
            h = blocks[i](h, positions, &caches[i]);
        }
        return rms_norm_to<InProducts>(h, norm.weight, norm.eps);
    }

    /**
     * @brief How likely each token is to come next, for each row that the model has returned
     *
     * There are many different tokens, so only call this for the rows that are needed.
     */
    template <std::floating_point In>
    Tensor<T, D> logits(const Tensor<In, D> &h) const {
        return matmul(h.template to<InProducts>(), embeddings.weight.mT());
    }

    auto members(this auto &self) { return std::tie(self.embeddings, self.blocks, self.norm); }
};
