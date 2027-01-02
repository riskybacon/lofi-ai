/**
 * @brief A small GPT, built like nanoGPT (https://github.com/karpathy/nanoGPT)
 *
 * It reads tokens, for example the numbers of characters, and predicts the next one at each position.
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <iterator>
#include <limits>
#include <random>
#include <tuple>
#include <vector>

#include <lofi/fused.hpp>
#include <lofi/nn.hpp>
#include <lofi/optim.hpp>

/**
 * @brief Tokens first collect information from each other, then each one works on its own
 */
template <std::floating_point T, Device D, std::floating_point InProducts, std::floating_point InWeight>
struct Block : Module {
    LayerNorm<T, D> attention_norm;
    CausalSelfAttention<T, D, InProducts, InWeight> attention;
    LayerNorm<T, D> mlp_norm;
    Linear<T, D, InProducts, InWeight> expand;
    Linear<T, D, InProducts, InWeight> shrink;
    Dropout dropout;

    Block(const size_t channels, const size_t heads, std::mt19937 &gen, const double dropout)
        : attention_norm(channels), attention(channels, heads, gen, dropout), mlp_norm(channels),
          expand(channels, 4 * channels, gen), shrink(4 * channels, channels, gen), dropout(dropout, gen) {}

    Tensor<T, D> operator()(const Tensor<T, D> &x, const Tensor<T, D> &mask) const {
        const auto h = x + dropout(attention(attention_norm(x), mask));
        if (no_grad_) {
            // The same, but one operation if nothing needs its gradient
            const auto x_mlp = mlp_norm(h).template to<InProducts>();
            const auto weight = expand.weight.template to<InProducts>();
            return h + dropout(shrink(matmul_add_gelu_to<InProducts>(x_mlp, weight, *expand.bias)));
        }
        return h + dropout(shrink(gelu(expand(mlp_norm(h)))));
    }

    auto members(this auto &self) {
        return std::tuple{named("attention_norm", self.attention_norm),
                          named("attention", self.attention),
                          named("mlp_norm", self.mlp_norm),
                          named("expand", self.expand),
                          named("shrink", self.shrink),
                          named("dropout", self.dropout)};
    }
};

struct GptConfig {
    size_t vocab_size;   //< Number of different tokens
    size_t context_size; //< How many tokens it can look at
    size_t channels = 128;
    size_t heads = 4;
    size_t layers = 4;
    double dropout = 0; //< How likely a number becomes 0 in training, see Dropout

    bool operator==(const GptConfig &) const = default;
};

/**
 * @tparam InProducts, InWeight The types for matrix products and for their weights, see Linear
 */
template <std::floating_point T, Device D = Device::CPU, std::floating_point InProducts = T,
          std::floating_point InWeight = T>
struct Gpt : Module {
    GptConfig config;
    Embedding<T, D> token_embeddings;
    Tensor<T, D> position_embeddings;
    std::vector<Block<T, D, InProducts, InWeight>> blocks;
    LayerNorm<T, D> norm;
    Linear<T, D, InProducts, InWeight> head;
    Dropout dropout;
    Tensor<T, D> mask;

    /**
     * @param gen For the start values. With dropout, the model also uses it in each step of the training, so it must
     *            exist as long as the model.
     */
    Gpt(const GptConfig &config, std::mt19937 &gen)
        : config(config), token_embeddings(config.vocab_size, config.channels, gen, 0.02),
          position_embeddings(Tensor<T, D>::randn({config.context_size, config.channels}, gen, 0.02)),
          blocks(make_blocks(config, gen)), norm(config.channels), head(config.channels, config.vocab_size, gen),
          dropout(config.dropout, gen), mask({config.context_size, config.context_size}) {
        for (size_t i = 0; i < config.context_size; ++i) {
            mask.slice({{i, i + 1}, {i + 1, config.context_size}}) = -std::numeric_limits<T>::infinity();
        }
    }

    /**
     * @brief How likely each token is to come next, as (batch, tokens, vocab_size) logits
     *
     * @param tokens (batch, tokens), with at most context_size tokens
     */
    Tensor<T, D> operator()(const Tensor<size_t, D> &tokens) const {
        const size_t n = tokens.extents(1);
        const auto n_mask = mask.slice({{0, n}, {0, n}});

        auto h = dropout(token_embeddings(tokens) + position_embeddings.slice({{0, n}}));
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
    Tensor<T, D> loss(const Tensor<size_t, D> &tokens, const Tensor<size_t, D> &next_tokens) const {
        const auto logits = (*this)(tokens);
        return cross_entropy(logits.view({tokens.size(), config.vocab_size}), next_tokens.view({tokens.size()}));
    }

    auto members(this auto &self) {
        return std::tuple{named("token_embeddings", self.token_embeddings),
                          named("position_embeddings", self.position_embeddings),
                          named("blocks", self.blocks),
                          named("norm", self.norm),
                          named("head", self.head),
                          named("dropout", self.dropout)};
    }

  private:
    static std::vector<Block<T, D, InProducts, InWeight>> make_blocks(const GptConfig &config, std::mt19937 &gen) {
        std::vector<Block<T, D, InProducts, InWeight>> blocks;
        for (size_t i = 0; i < config.layers; ++i) {
            blocks.emplace_back(config.channels, config.heads, gen, config.dropout);
        }
        return blocks;
    }
};

/**
 * @brief Adam for a GPT, with weight decay only for its matrices, like in nanoGPT
 *
 * A bias or a layer norm has only a few numbers for each channel. They can't memorize much, so making them smaller
 * doesn't help.
 */
template <std::floating_point T, Device D = Device::CPU>
struct GptAdam : Module {
    Adam<T, D> matrices;
    Adam<T, D> others;

    GptAdam(const std::vector<Tensor<T, D>> &parameters, const AdamOptions<T> &options)
        : matrices(select(parameters, true), options),
          others(select(parameters, false), {.beta1 = options.beta1, .beta2 = options.beta2, .eps = options.eps}) {}

    void step(const T learning_rate) {
        matrices.step(learning_rate);
        others.step(learning_rate);
    }

    auto members(this auto &self) { return std::tuple{named("matrices", self.matrices), named("others", self.others)}; }

  private:
    static std::vector<Tensor<T, D>> select(const std::vector<Tensor<T, D>> &parameters, const bool matrices) {
        std::vector<Tensor<T, D>> out;
        std::ranges::copy_if(parameters, std::back_inserter(out),
                             [&](const auto &parameter) { return (parameter.rank() > 1) == matrices; });
        return out;
    }
};
