/**
 * @brief A small GPT, built like nanoGPT (https://github.com/karpathy/nanoGPT)
 *
 * It reads tokens, for example the numbers of characters, and predicts the next one at each position.
 *
 * The layers move to lofi/nn.hpp when that no longer uses Matrix.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <iterator>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

#include <lofi/tensor.hpp>

/**
 * @brief Random start values, small enough that an untrained model finds all tokens about equally likely
 */
template <std::floating_point T>
Tensor<T> random_weight(const extent_type &extents, std::mt19937 &gen) {
    const auto out = Tensor<T>::empty(extents);
    std::normal_distribution<T> dist(0, 0.02);
    std::ranges::generate(out, [&]() { return dist(gen); });
    return out;
}

/**
 * @brief The parameters of several layers
 */
template <typename T, typename... Layers>
std::vector<Tensor<T>> join_parameters(const Layers &...layers) {
    std::vector<Tensor<T>> all;
    (std::ranges::copy(layers.parameters(), std::back_inserter(all)), ...);
    return all;
}

/**
 * @brief x, times the probability that a normally distributed number is smaller than x. Like F.gelu(x).
 *
 * This is similar to max(x, 0), but smooth.
 */
template <std::floating_point T>
Tensor<T> gelu(const Tensor<T> &x) {
    const auto probability = 0.5 * (1 + (x / std::numbers::sqrt2_v<T>) .erf());
    return x * probability;
}

template <std::floating_point T>
struct Linear {
    Tensor<T> weight;
    Tensor<T> bias;

    Linear(const size_t in, const size_t out, std::mt19937 &gen)
        : weight(random_weight<T>({in, out}, gen)), bias(Tensor<T>::zeros({out})) {}

    Tensor<T> operator()(const Tensor<T> &x) const { return matmul(x, weight) + bias; }

    std::vector<Tensor<T>> parameters() const { return {weight, bias}; }
};

/**
 * @brief Gives the channels of each token the mean 0 and the variance 1, then a learned mean and scale
 */
template <std::floating_point T>
struct LayerNorm {
    Tensor<T> weight;
    Tensor<T> bias;

    explicit LayerNorm(const size_t channels)
        : weight(Tensor<T>::ones({channels})), bias(Tensor<T>::zeros({channels})) {}

    Tensor<T> operator()(const Tensor<T> &x) const { return weight * x.standardize(x.rank() - 1, 1e-5).values + bias; }

    std::vector<Tensor<T>> parameters() const { return {weight, bias}; }
};

/**
 * @brief Lets each token collect information from itself and the tokens before it
 *
 * Each token has a query (what it looks for), a key (what it offers) and a value (what it tells the
 * others). A token gets the average of the values, weighted by how well its query fits to their keys.
 * Each head does this with its own part of the channels.
 */
template <std::floating_point T>
struct CausalSelfAttention {
    size_t heads;
    Linear<T> queries_keys_values;
    Linear<T> projection;

    CausalSelfAttention(const size_t channels, const size_t heads, std::mt19937 &gen)
        : heads(heads), queries_keys_values(channels, 3 * channels, gen), projection(channels, channels, gen) {}

    /**
     * @param x (batch, tokens, channels)
     * @param mask (tokens, tokens), with 0 where a row may use a column, and -infinity where not
     */
    Tensor<T> operator()(const Tensor<T> &x, const Tensor<T> &mask) const {
        const size_t batch = x.extents(0);
        const size_t tokens = x.extents(1);
        const size_t channels = x.extents(2);
        const size_t head_size = channels / heads;

        const auto all = queries_keys_values(x);
        const auto split_heads = [&](const size_t part) { // To (batch, heads, tokens, head_size)
            return all.slice({{0, batch}, {0, tokens}, {part * channels, (part + 1) * channels}})
                .view({batch, tokens, heads, head_size})
                .transpose(1, 2);
        };
        const auto queries = split_heads(0);
        const auto keys = split_heads(1);
        const auto values = split_heads(2);

        const auto scores = matmul(queries, keys.mT()) / std::sqrt(static_cast<T>(head_size));
        const auto collected = matmul((scores + mask).softmax(3), values);
        return projection(collected.transpose(1, 2).copy().view({batch, tokens, channels}));
    }

    std::vector<Tensor<T>> parameters() const { return join_parameters<T>(queries_keys_values, projection); }
};

/**
 * @brief Tokens first collect information from each other, then each one works on its own
 */
template <std::floating_point T>
struct Block {
    LayerNorm<T> attention_norm;
    CausalSelfAttention<T> attention;
    LayerNorm<T> mlp_norm;
    Linear<T> expand;
    Linear<T> shrink;

    Block(const size_t channels, const size_t heads, std::mt19937 &gen)
        : attention_norm(channels), attention(channels, heads, gen), mlp_norm(channels),
          expand(channels, 4 * channels, gen), shrink(4 * channels, channels, gen) {}

    Tensor<T> operator()(const Tensor<T> &x, const Tensor<T> &mask) const {
        const auto h = x + attention(attention_norm(x), mask);
        return h + shrink(gelu(expand(mlp_norm(h))));
    }

    std::vector<Tensor<T>> parameters() const {
        return join_parameters<T>(attention_norm, attention, mlp_norm, expand, shrink);
    }
};

struct GptConfig {
    size_t vocab_size;   //< Number of different tokens
    size_t context_size; //< How many tokens it can look at
    size_t channels = 128;
    size_t heads = 4;
    size_t layers = 4;
};

template <std::floating_point T>
struct Gpt {
    GptConfig config;
    Tensor<T> token_embeddings;
    Tensor<T> position_embeddings;
    std::vector<Block<T>> blocks;
    LayerNorm<T> norm;
    Linear<T> head;
    Tensor<T> mask;

    Gpt(const GptConfig &config, std::mt19937 &gen)
        : config(config), token_embeddings(random_weight<T>({config.vocab_size, config.channels}, gen)),
          position_embeddings(random_weight<T>({config.context_size, config.channels}, gen)),
          blocks(make_blocks(config, gen)), norm(config.channels), head(config.channels, config.vocab_size, gen),
          mask({config.context_size, config.context_size}) {
        for (size_t i = 0; i < config.context_size; ++i) {
            mask.slice({{i, i + 1}, {i + 1, config.context_size}}) = -std::numeric_limits<T>::infinity();
        }
    }

    /**
     * @brief How likely each token is to come next, as (batch, tokens, vocab_size) logits
     *
     * @param tokens (batch, tokens), with at most context_size tokens
     */
    Tensor<T> operator()(const Tensor<size_t> &tokens) const {
        const size_t n = tokens.extents(1);
        const auto n_mask = mask.slice({{0, n}, {0, n}});

        auto h = token_embeddings[tokens] + position_embeddings.slice({{0, n}});
        for (const auto &block : blocks) {
            h = block(h, n_mask);
        }
        return head(norm(h));
    }

    /**
     * @brief The mean cross entropy over all positions
     *
     * @param tokens (batch, tokens)
     * @param next_tokens The right answers, with the same extents
     */
    Tensor<T> loss(const Tensor<size_t> &tokens, const Tensor<size_t> &next_tokens) const {
        const auto logits = (*this)(tokens);
        return cross_entropy(logits.view({tokens.size(), config.vocab_size}), next_tokens.view({tokens.size()}));
    }

    std::vector<Tensor<T>> parameters() const {
        std::vector<Tensor<T>> all = {token_embeddings, position_embeddings};
        for (const auto &block : blocks) {
            std::ranges::copy(block.parameters(), std::back_inserter(all));
        }
        std::ranges::copy(join_parameters<T>(norm, head), std::back_inserter(all));
        return all;
    }

  private:
    static std::vector<Block<T>> make_blocks(const GptConfig &config, std::mt19937 &gen) {
        std::vector<Block<T>> blocks;
        for (size_t i = 0; i < config.layers; ++i) {
            blocks.emplace_back(config.channels, config.heads, gen);
        }
        return blocks;
    }
};
