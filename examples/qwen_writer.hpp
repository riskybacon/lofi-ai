/**
 * @brief Continues a text with Qwen3, one token at a time
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <examples/device.hpp>
#include <examples/qwen.hpp>

#ifdef RUN_ON_GPU
#include <lofi/cuda_graph.hpp>
#endif

/**
 * @brief Remembers the text so far, as the keys and values of its tokens. The model must exist as long as this is used.
 *
 * On the GPU, single tokens use a CUDA graph, so that the CPU doesn't have to start each kernel for each token. The
 * extents in a graph are fixed, so it always reads the same number of keys and values. Reading the whole cache would be
 * slow for a short text, so there is a new graph after each graph_step tokens.
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
class QwenWriter {
    const Qwen<T, D, InProducts> &model_;
    size_t context_size_;
    size_t num_tokens_ = 0; //< So far
    QwenPositions<T, D> rotations_;
    std::vector<QwenCache<D, InProducts>> caches_;

    // For the graph: the next token, its position, and a mask that hides the rest of the cache
    Tensor<size_t, D> token_{extent_type{1, 1}};
    Tensor<size_t, D> position_{extent_type{1}};
    Tensor<T, D> mask_;
    Tensor<T, D> zero_{extent_type{1, 1}};
    std::optional<Tensor<T, D>> logits_;
#ifdef RUN_ON_GPU
    // Recording takes 17 ms on an Orin, and each key that isn't used yet about 1 us per token. A smaller or larger step
    // would take longer for a long text.
    static constexpr size_t graph_step = 256;
    std::optional<CudaGraph> graph_;
    size_t graph_keys_ = 0; //< How many keys the graph reads

    /**
     * @brief Record the graph for a text with num_tokens tokens, unless this one is right already
     */
    void prepare_graph(const size_t num_tokens) {
        const size_t num_keys = std::min((num_tokens + graph_step - 1) / graph_step * graph_step, context_size_);
        if (num_keys == graph_keys_) {
            return;
        }
        check_cuda(cudaStreamSynchronize(cuda_stream())); // The old one could still run
        graph_.reset();
        graph_.emplace([&] {
            mask_.index_copy(1, position_, zero_);
            logits_ = compute(token_, position_, mask_.slice({{0, 1}, {0, num_keys}}));
        });
        graph_keys_ = num_keys;
    }
#endif

    void check_size(const size_t count) const {
        if (count == 0 || count > context_size_ - num_tokens_) {
            throw std::length_error("QwenWriter: there are no tokens, or more than fit into the context");
        }
    }

    Tensor<T, D> compute(const Tensor<size_t, D> &tokens, const Tensor<size_t, D> &rows, const Tensor<T, D> &mask) {
        const auto h = model_(tokens, {rotations_.cos[rows], rotations_.sin[rows], mask, rows}, caches_);
        // There are many different tokens, so this is only for the last one of the text
        const auto last = h.slice({{0, 1}, {tokens.size() - 1, tokens.size()}});
        return model_.logits(last).view({model_.config.vocab_size});
    }

  public:
    /**
     * @param context_size How many tokens the text can have
     */
    explicit QwenWriter(const Qwen<T, D, InProducts> &model, const size_t context_size)
        : model_(model), context_size_(context_size), rotations_(make_rotations<T, D>(model.config, context_size)),
          mask_({1, context_size}) {
        for (size_t i = 0; i < model.config.layers; ++i) {
            caches_.emplace_back(model.config, context_size);
        }
        mask_ = -std::numeric_limits<T>::infinity();
#ifdef RUN_ON_GPU
        no_grad ng_;
        prepare_graph(1);
#endif
    }

    size_t size() const { return num_tokens_; }

    /**
     * @brief Continue the text with these tokens
     *
     * @return How likely each token is to come next, as logits. The next call can change them.
     */
    Tensor<T, D> read(const std::span<const size_t> tokens) {
        check_size(tokens.size());
        no_grad ng_;
#ifdef RUN_ON_GPU
        if (tokens.size() == 1) {
            prepare_graph(num_tokens_ + 1);
            token_.copy_from(Tensor<size_t>({1, 1}, {tokens[0]}));
            position_.copy_from(Tensor<size_t>({1}, {num_tokens_}));
            graph_->run();
            ++num_tokens_;
            return *logits_;
        }
#endif
        const size_t n = tokens.size();
        const Tensor<size_t> rows({n});
        for (size_t i = 0; i < n; ++i) {
            rows.elements().data[i] = num_tokens_ + i;
        }
        const Tensor<size_t> all({1, n}, {tokens.begin(), tokens.end()});
        const auto logits = compute(all.template to<D>(), rows.template to<D>(), make_mask<T, D>(n, num_tokens_));
        mask_.slice({{0, 1}, {num_tokens_, num_tokens_ + n}}) = 0;
        num_tokens_ += n;
        return logits;
    }

    /**
     * @brief Forget the text, to start a new one
     */
    void clear() {
        num_tokens_ = 0;
        mask_ = -std::numeric_limits<T>::infinity();
    }
};
