/**
 * @brief Continues a text with Qwen3, one token at a time
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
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
 * On the GPU, single tokens use a CUDA graph, so that the CPU doesn't have to start each kernel for each token.
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
class QwenGenerator {
    struct Prediction {
        Tensor<T, D> logits;
        Tensor<size_t, D> most_likely;
    };

    const QwenModel<T, D, InProducts> &model_;
    size_t context_size_;
    size_t num_tokens_ = 0; //< So far
    QwenPositions<T, D> rotations_;
    std::vector<QwenCache<D, InProducts>> caches_;
    std::optional<Prediction> next_; //< After the text so far

    // For the graph: the next token and its position
    Tensor<size_t, D> token_{extent_type{1, 1}};
    Tensor<size_t, D> position_{extent_type{1}};
#ifdef RUN_ON_GPU
    std::optional<CudaGraph> graph_;
    std::optional<Prediction> graph_result_;
#endif

    void check_size(const size_t count) const {
        if (count == 0 || count > context_size_ - num_tokens_) {
            throw std::length_error("QwenGenerator: there are no tokens, or more than fit into the context");
        }
    }

    Prediction compute(const Tensor<size_t, D> &tokens, const Tensor<size_t, D> &rows, const Tensor<T, D> &mask) {
        const auto places = Tensor<size_t, D>::zeros({tokens.size() == 1 ? 1UZ : 0UZ});
        const auto h = model_(tokens, {rotations_.cos[rows], rotations_.sin[rows], mask, rows, places}, caches_);
        // There are many different tokens, so this is only for the last one of the text
        const auto last = h.slice({{0, 1}, {tokens.size() - 1, tokens.size()}});
        const auto logits = model_.logits(last).view({model_.config.vocab_size});
        return {logits, logits.argmax(0)};
    }

  public:
    /**
     * @param context_size How many tokens the text can have
     */
    explicit QwenGenerator(const QwenModel<T, D, InProducts> &model, const size_t context_size)
        : model_(model), context_size_(context_size), rotations_(make_rotations<T, D>(model.config, context_size)) {
        for (size_t i = 0; i < model.config.layers; ++i) {
            caches_.emplace_back(model.config, 1, context_size);
        }
#ifdef RUN_ON_GPU
        no_grad ng_;
        graph_.emplace([&] { graph_result_ = compute(token_, position_, {}); });
#endif
    }

    size_t size() const { return num_tokens_; }

    /**
     * @brief Continue the text with these tokens
     *
     * @return How likely each token is to come next, as logits. The next call can change them.
     */
    Tensor<T, D> append(const std::span<const size_t> tokens) {
        check_size(tokens.size());
        no_grad ng_;
#ifdef RUN_ON_GPU
        if (tokens.size() == 1) {
            token_.copy_from(Tensor<size_t>({1, 1}, {tokens[0]}));
            position_.copy_from(Tensor<size_t>({1}, {num_tokens_}));
            graph_->run();
            ++num_tokens_;
            next_ = graph_result_;
            return next_->logits;
        }
#endif
        const size_t n = tokens.size();
        const Tensor<size_t> rows({n});
        for (size_t i = 0; i < n; ++i) {
            rows.elements().data[i] = num_tokens_ + i;
        }
        const Tensor<size_t> all({1, n}, {tokens.begin(), tokens.end()});
        next_ = compute(all.template to<D>(), rows.template to<D>(), make_mask<T, D>(n, num_tokens_));
        num_tokens_ += n;
        return next_->logits;
    }

    /**
     * @brief The token that most likely comes next. The graph already finds it, so this is faster than argmax().
     */
    size_t most_likely() const {
        if (!next_) {
            throw std::logic_error("QwenGenerator: there is no text yet");
        }
        return next_->most_likely.item();
    }

    /**
     * @brief Forget the text, to start a new one
     */
    void clear() {
        num_tokens_ = 0;
        next_.reset();
    }
};
