/**
 * @brief Continues texts with Qwen3, one token at a time
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <format>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <examples/device.hpp>
#include <examples/qwen.hpp>

#ifdef RUN_ON_GPU
#include <lofi/cuda_graph.hpp>
#endif

struct QwenLimits {
    size_t max_texts = 1;       //< How many texts there can be at once
    size_t context_size = 1024; //< How many tokens each text can have
};

/**
 * @brief Remembers several texts, as the keys and values of their tokens, and continues all of them at once
 *
 *     QwenGenerator generator(model, {.max_texts = 8});
 *     const size_t text = generator.add(prompt);
 *     for (const auto &[text, token] : generator.decode()) { ... } // Again and again
 *     generator.remove(text);
 *
 * Reading the weights takes most of the time for a token, and all texts share that. The model must exist as long as
 * this is used.
 *
 * Each text has a place in the caches, and its number is also the number of the text. On the GPU, there is a CUDA graph
 * for 1, 2, 4, 8... texts, so that the CPU doesn't have to start each kernel for each token.
 */
template <std::floating_point T, Device D, std::floating_point InProducts>
class QwenGenerator {
  public:
    struct NewToken {
        size_t text;
        size_t token;

        bool operator==(const NewToken &other) const = default;
    };

  private:
    const QwenModel<T, D, InProducts> &model_;
    QwenLimits limits_;
    QwenPositions<T, D> rotations_;
    std::vector<QwenCache<D, InProducts>> caches_;

    struct Text {
        size_t size = 0;        //< The number of tokens
        size_t most_likely = 0; //< The next one, if it isn't in result_
    };
    std::vector<std::optional<Text>> texts_; //< The text in each place, if there is one

    /**
     * @brief What the GPU has computed last, or is still computing
     */
    struct Result {
        std::vector<size_t> texts;
        Tensor<size_t, D> most_likely; //< For each of these texts
    };
    std::optional<Result> result_; //< Until the CPU needs it

    struct Prediction {
        Tensor<T, D> logits;           //< A row for each text
        Tensor<size_t, D> most_likely; //< One token for each text
    };

#ifdef RUN_ON_GPU
    struct Graph {
        Tensor<size_t, D> tokens;
        Tensor<size_t, D> positions;
        Tensor<size_t, D> places;
        Prediction prediction;
        std::optional<CudaGraph> graph;
    };
    std::vector<Graph> graphs_; //< For 1, 2, 4, 8, 16, 24... texts
#endif

    Prediction predict(const Tensor<InProducts, D> &h) const {
        const auto logits = model_.logits(h).view({h.extents(1), model_.config.vocab_size});
        return {logits, logits.argmax(1)};
    }

    /**
     * @brief Read one token for each text
     */
    Prediction read_one_each(const Tensor<size_t, D> &tokens, const Tensor<size_t, D> &positions,
                             const Tensor<size_t, D> &places) {
        // The model gets them like the tokens of one text, so that their products are one product of matrices
        return predict(model_(tokens.view({1, tokens.size()}),
                              {rotations_.cos[positions], rotations_.sin[positions], {}, positions, places}, caches_));
    }

    /**
     * @brief Add one token to each of these texts
     *
     * @return The logits, with a row for each text
     */
    Tensor<T, D> add_one_each(const std::vector<size_t> &texts, std::vector<size_t> tokens) {
        std::vector<size_t> places = texts;
        std::vector<size_t> positions;
        for (const size_t text : texts) {
            positions.push_back(texts_[text]->size);
        }
        const auto to_tensor = [](const std::vector<size_t> &x) { return Tensor<size_t>({x.size()}, x); };
#ifdef RUN_ON_GPU
        auto &graph = *std::ranges::find_if(graphs_, [&](const Graph &x) { return x.places.size() >= texts.size(); });
        // The other rows compute something that nobody needs, in places without a text
        for (size_t place = 0; places.size() < graph.places.size(); ++place) {
            if (!texts_[place]) {
                places.push_back(place);
                positions.push_back(0);
                tokens.push_back(0);
            }
        }
        graph.tokens.copy_from(to_tensor(tokens));
        graph.positions.copy_from(to_tensor(positions));
        graph.places.copy_from(to_tensor(places));
        graph.graph->run();
        const Prediction prediction = graph.prediction;
#else
        const Prediction prediction = read_one_each(to_tensor(tokens), to_tensor(positions), to_tensor(places));
#endif
        for (const size_t text : texts) {
            ++texts_[text]->size;
        }
        result_ = {texts, prediction.most_likely};
        return prediction.logits.slice({{0, texts.size()}});
    }

    /**
     * @brief Wait for the last result and give each text its most likely token
     */
    void fetch_result() {
        if (result_) {
            const auto tokens = result_->most_likely.template to<Device::CPU>();
            for (size_t i = 0; i < result_->texts.size(); ++i) {
                if (auto &text = texts_[result_->texts[i]]) {
                    text->most_likely = tokens.at(i);
                }
            }
            result_.reset();
        }
    }

    void check_size(const size_t before, const size_t count) const {
        if (count == 0 || count > limits_.context_size - before) {
            throw std::length_error("QwenGenerator: there are no tokens, or more than fit into the context");
        }
    }

  public:
    explicit QwenGenerator(const QwenModel<T, D, InProducts> &model, const QwenLimits &limits = {})
        : model_(model), limits_(limits), rotations_(make_rotations<T, D>(model.config, limits.context_size)),
          texts_(limits.max_texts) {
        if (limits.max_texts == 0) {
            throw std::invalid_argument("QwenGenerator: there has to be a place for a text");
        }
        no_grad ng_;
        for (size_t i = 0; i < model.config.layers; ++i) {
            caches_.emplace_back(model.config, limits.max_texts, limits.context_size);
        }
#ifdef RUN_ON_GPU
        // Rows without a text cost time. On an Orin, 40 texts took 2.4 ms less with a graph for 40 than for 64.
        for (size_t n = 0; n < limits.max_texts;) {
            n = std::min(n < 8 ? std::max<size_t>(2 * n, 1) : n + 8, limits.max_texts);
            const extent_type texts = {n};
            Graph graph{.tokens = Tensor<size_t, D>(texts),
                        .positions = Tensor<size_t, D>(texts),
                        .places = Tensor<size_t, D>(texts)};
            graph.graph.emplace([&] { graph.prediction = read_one_each(graph.tokens, graph.positions, graph.places); });
            graphs_.push_back(std::move(graph));
        }
#endif
    }

    /**
     * @brief Start a text with these tokens
     *
     * @return Its number. After remove(), another text can get the same one.
     */
    size_t add(const std::span<const size_t> prompt) {
        const auto place = std::ranges::find_if(texts_, [](const auto &text) { return !text; });
        if (place == texts_.end()) {
            throw std::length_error(std::format("QwenGenerator: there are already {} texts", limits_.max_texts));
        }
        check_size(0, prompt.size());
        fetch_result(); // Of the text that was in this place before
        place->emplace();
        const auto text = static_cast<size_t>(place - texts_.begin());
        try {
            append(text, prompt);
        } catch (...) {
            place->reset();
            throw;
        }
        return text;
    }

    /**
     * @brief Continue a text with these tokens
     *
     * @return How likely each token is to come next, as logits. The next call of any method can change them.
     */
    Tensor<T, D> append(const size_t text, const std::span<const size_t> tokens) {
        const size_t before = size(text);
        const size_t n = tokens.size();
        check_size(before, n);
        no_grad ng_;
        fetch_result();
        if (n == 1) {
            return add_one_each({text}, {tokens[0]}).select(0, 0);
        }
        const Tensor<size_t> cpu_rows({n});
        std::ranges::iota(cpu_rows.elements().data, cpu_rows.elements().data + n, before);
        const auto rows = cpu_rows.template to<D>();
        std::vector<QwenCache<D, InProducts>> caches;
        for (const auto &cache : caches_) {
            caches.push_back(cache.place(text));
        }
        const Tensor<size_t> all({1, n}, {tokens.begin(), tokens.end()});
        const auto h = model_(all.template to<D>(),
                              {rotations_.cos[rows], rotations_.sin[rows], make_mask<T, D>(n, before), rows}, caches);
        // There are many different tokens, so this is only for the last one of the text
        const auto prediction = predict(h.slice({{0, 1}, {n - 1, n}}));
        texts_[text]->size += n;
        result_ = {{text}, prediction.most_likely};
        return prediction.logits.select(0, 0);
    }

    /**
     * @brief Continue each text with its most likely next token. Every text needs space for one more.
     *
     * The GPU then already computes the tokens after them, while the CPU can use these.
     *
     * @return The new token of each text
     */
    std::vector<NewToken> decode() {
        no_grad ng_;
        fetch_result();
        std::vector<NewToken> out;
        std::vector<size_t> texts;
        std::vector<size_t> tokens;
        for (size_t i = 0; i < texts_.size(); ++i) {
            if (texts_[i]) {
                check_size(texts_[i]->size, 1);
                out.push_back({i, texts_[i]->most_likely});
                texts.push_back(i);
                tokens.push_back(texts_[i]->most_likely);
            }
        }
        if (!texts.empty()) {
            add_one_each(texts, tokens);
        }
        return out;
    }

    /**
     * @brief The token that most likely comes next, which decode() would add
     */
    size_t most_likely(const size_t text) {
        size(text); // Throws if there is no such text
        no_grad ng_;
        fetch_result();
        return texts_[text]->most_likely;
    }

    /**
     * @brief The number of tokens of a text
     */
    size_t size(const size_t text) const {
        if (text >= texts_.size() || !texts_[text]) {
            throw std::out_of_range(std::format("QwenGenerator: there is no text {}", text));
        }
        return texts_[text]->size;
    }

    /**
     * @brief Forget a text, so that there is space for another one
     */
    void remove(const size_t text) {
        size(text); // Throws if there is no such text
        texts_[text].reset();
    }
};
