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
    Tensor<T, D> cos;  //< (tokens, head_size / 2)
    Tensor<T, D> sin;  //< The same
    Tensor<T, D> mask; //< (tokens, tokens), with 0 where a row may use a column, and -infinity where not

    QwenPositions(const QwenConfig &config, const size_t num_tokens) {
        no_grad ng_;
        Tensor<T> cos_on_cpu({num_tokens, config.head_size / 2});
        Tensor<T> sin_on_cpu({num_tokens, config.head_size / 2});
        const Tensor<T> mask_on_cpu({num_tokens, num_tokens});
        for (size_t i = 0; i < num_tokens; ++i) {
            for (size_t j = 0; j < config.head_size / 2; ++j) {
                const double exponent = 2 * static_cast<double>(j) / static_cast<double>(config.head_size);
                const double angle = static_cast<double>(i) * std::pow(config.rotation_base, -exponent);
                cos_on_cpu.at(i, j) = static_cast<T>(std::cos(angle));
                sin_on_cpu.at(i, j) = static_cast<T>(std::sin(angle));
            }
            mask_on_cpu.slice({{i, i + 1}, {i + 1, num_tokens}}) = -std::numeric_limits<T>::infinity();
        }
        cos = cos_on_cpu.template to<D>();
        sin = sin_on_cpu.template to<D>();
        mask = mask_on_cpu.template to<D>();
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
     * @param x (batch, tokens, channels)
     */
    Tensor<T, D> operator()(const Tensor<T, D> &x, const QwenPositions<T, D> &positions) const {
        const size_t batch = x.extents(0);
        const size_t tokens = x.extents(1);
        const size_t shared_by = heads / key_value_heads;

        // (batch, heads, tokens, head_size)
        const auto divide = [&](const Tensor<T, D> &all, const size_t num_heads) {
            return all.view({batch, tokens, num_heads, head_size}).transpose(1, 2);
        };
        const auto q = rotate(query_norm(divide(queries(x), heads)), positions.cos, positions.sin);
        const auto k = rotate(key_norm(divide(keys(x), key_value_heads)), positions.cos, positions.sin);
        const auto v = divide(values(x), key_value_heads).copy();

        // The heads with queries that share keys and values are a dimension of their own, so that these are repeated
        const auto q_in = q.view({batch, key_value_heads, shared_by, tokens, head_size}).template to<InProducts>();
        const auto k_in = k.view({batch, key_value_heads, 1, tokens, head_size}).template to<InProducts>();
        const auto v_in = v.view({batch, key_value_heads, 1, tokens, head_size}).template to<InProducts>();

        const auto scores = matmul(q_in, k_in.mT()) / std::sqrt(static_cast<T>(head_size));
        const auto collected = matmul((scores + positions.mask).softmax(4).template to<InProducts>(), v_in);
        const auto by_token = collected.view({batch, heads, tokens, head_size}).transpose(1, 2).copy();
        return projection(by_token.view({batch, tokens, heads * head_size}));
    }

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

    Tensor<T, D> operator()(const Tensor<T, D> &x) const { return shrink(silu(gate(x)) * expand(x)); }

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

    Tensor<T, D> operator()(const Tensor<T, D> &x, const QwenPositions<T, D> &positions) const {
        const auto h = x + attention(attention_norm(x), positions);
        return h + mlp(mlp_norm(h));
    }

    auto members(this auto &self) { return std::tie(self.attention_norm, self.attention, self.mlp_norm, self.mlp); }
};

/**
 * @tparam InProducts The type for matrix products and for the weights, like std::bfloat16_t. Everything else is in T.
 */
template <std::floating_point T, Device D = Device::CPU, std::floating_point InProducts = T>
struct Qwen : Module {
    QwenConfig config;
    Embedding<T, D, InProducts> embeddings;
    std::vector<QwenBlock<T, D, InProducts>> blocks;
    RmsNorm<T, D> norm;

    /**
     * @param folder With config.json and model.safetensors
     */
    explicit Qwen(const std::filesystem::path &folder)
        : Qwen(QwenConfig::read(folder / "config.json"), SafetensorsFile(folder / "model.safetensors")) {}

    Qwen(const QwenConfig &config, const SafetensorsFile &file) : Qwen(config, QwenWeights<T, D, InProducts>(file)) {}

    Qwen(const QwenConfig &config, const QwenWeights<T, D, InProducts> &weights)
        : config(config), embeddings(weights.embedding("model.embed_tokens", config.vocab_size, config.channels)),
          norm(weights.norm("model.norm", config.channels, config.norm_eps)) {
        for (size_t i = 0; i < config.layers; ++i) {
            blocks.emplace_back(config, weights, std::format("model.layers.{}", i));
        }
    }

    /**
     * @brief What the model knows about each token, as (batch, tokens, channels)
     *
     * @param tokens (batch, tokens)
     */
    Tensor<T, D> operator()(const Tensor<size_t, D> &tokens) const {
        const QwenPositions<T, D> positions(config, tokens.extents(1));
        auto h = embeddings(tokens);
        for (const auto &block : blocks) {
            h = block(h, positions);
        }
        return norm(h);
    }

    /**
     * @brief How likely each token is to come next, for each row that the model has returned
     *
     * There are many different tokens, so only call this for the rows that are needed.
     */
    Tensor<T, D> logits(const Tensor<T, D> &h) const {
        return matmul(h.template to<InProducts>(), embeddings.weight.mT());
    }

    auto members(this auto &self) { return std::tie(self.embeddings, self.blocks, self.norm); }
};
