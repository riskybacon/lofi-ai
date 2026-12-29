/**
 * @brief Predicts the next token of a text with a GPT, on the CPU or with a CUDA graph
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <optional>
#include <span>
#include <vector>

#include <examples/device.hpp>
#include <examples/gpt.hpp>

#ifdef RUN_ON_GPU
#include <lofi/cuda_graph.hpp>
#endif

/**
 * @brief Computes how likely each token is to come next. The model must exist as long as this is used.
 */
template <std::floating_point T, Device D, std::floating_point InProducts = T, std::floating_point InWeight = T>
class Predictor {
    const Gpt<T, D, InProducts, InWeight> &model_;
    T temperature_;

  public:
    /**
     * @param temperature Below 1, it prefers likely tokens even more
     */
    explicit Predictor(const Gpt<T, D, InProducts, InWeight> &model, const T temperature = 1)
        : model_(model), temperature_(temperature) {}

    /**
     * @brief The probability of each token after this text. Only the last context_size tokens matter.
     */
    Tensor<T> operator()(const std::span<const size_t> text) const {
        no_grad ng_;
        const auto last = text.last(std::min(text.size(), model_.config.context_size));
        const auto logits = model_(Tensor<size_t>({1, last.size()}, {last.begin(), last.end()}));
        return (logits.select(1, last.size() - 1).select(0, 0) / temperature_).softmax(0);
    }
};

#ifdef RUN_ON_GPU
/**
 * @brief The same with a graph, so that the CPU doesn't have to start each kernel for each token
 *
 * The extents in a graph can't change, so this always uses the whole context. The tokens after a short text
 * don't matter, because the GPT only looks back.
 */
template <std::floating_point T, std::floating_point InProducts, std::floating_point InWeight>
class Predictor<T, Device::CUDA, InProducts, InWeight> {
    size_t context_size_;
    Tensor<size_t, Device::CUDA> tokens_;
    Tensor<size_t, Device::CUDA> last_{extent_type{1}}; //< The position of the last token of the text
    std::optional<Tensor<T, Device::CUDA>> probabilities_;
    std::optional<CudaGraph> graph_;

  public:
    explicit Predictor(const Gpt<T, Device::CUDA, InProducts, InWeight> &model, const T temperature = 1)
        : context_size_(model.config.context_size), tokens_(extent_type{1, context_size_}) {
        no_grad ng_;
        graph_.emplace([&] {
            const auto logits = model(tokens_).select(0, 0)[last_];
            probabilities_ = (logits.select(0, 0) / temperature).softmax(0);
        });
    }

    Tensor<T> operator()(const std::span<const size_t> text) {
        no_grad ng_;
        const auto last = text.last(std::min(text.size(), context_size_));
        std::vector<size_t> tokens(last.begin(), last.end());
        tokens.resize(context_size_);
        tokens_.copy_from(Tensor<size_t>({1, context_size_}, tokens));
        last_.copy_from(Tensor<size_t>({1}, {last.size() - 1}));
        graph_->run();
        return probabilities_->template to<Device::CPU>();
    }
};
#endif
