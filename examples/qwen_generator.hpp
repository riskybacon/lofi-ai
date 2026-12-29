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
    size_t prompt_tokens = 256; //< How many tokens of prompts decode() reads at most, while other texts wait for it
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
        size_t size = 0;             //< The number of tokens that the model has read
        std::vector<size_t> waiting; //< The ones after them, which it still has to read
        size_t most_likely = 0;      //< The next one after all of them, if it isn't in results_
    };
    std::vector<std::optional<Text>> texts_; //< The text in each place, if there is one

    /**
     * @brief What the GPU has computed last, or is still computing
     */
    struct Result {
        std::vector<size_t> texts;
        Tensor<size_t, D> most_likely; //< For each of these texts
    };
    std::vector<Result> results_; //< Until the CPU needs them
    std::vector<size_t> waiting_; //< The texts with waiting tokens, in the order in which they came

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
        // The other rows compute something that nobody needs. They write to places without a text, or behind a text
        // that still waits for its next tokens, which will replace it.
        for (size_t place = 0; places.size() < graph.places.size(); ++place) {
            if (!std::ranges::contains(texts, place)) {
                places.push_back(place);
                positions.push_back(texts_[place] ? texts_[place]->size : 0);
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
        results_.push_back({texts, prediction.most_likely});
        return prediction.logits.slice({{0, texts.size()}});
    }

    /**
     * @brief Add the next `count` waiting tokens of a text
     *
     * @return The logits after the last one, or nothing if there are more
     */
    Tensor<T, D> read_waiting(const size_t text, const size_t count) {
        auto &[before, waiting, most_likely] = *texts_[text];
        const std::vector<size_t> tokens(waiting.begin(), waiting.begin() + static_cast<ssize_t>(count));
        waiting.erase(waiting.begin(), waiting.begin() + static_cast<ssize_t>(count));
        if (waiting.empty()) {
            std::erase(waiting_, text);
        }
        if (count == 1) {
            fetch_results(); // The graph replaces its last ones
            return add_one_each({text}, tokens).select(0, 0);
        }
        const Tensor<size_t> cpu_rows({count});
        std::ranges::iota(cpu_rows.elements().data, cpu_rows.elements().data + count, before);
        const auto rows = cpu_rows.template to<D>();
        std::vector<QwenCache<D, InProducts>> caches;
        for (const auto &cache : caches_) {
            caches.push_back(cache.place(text));
        }
        const auto h =
            model_(Tensor<size_t>({1, count}, tokens).template to<D>(),
                   {rotations_.cos[rows], rotations_.sin[rows], make_mask<T, D>(count, before), rows}, caches);
        before += count;
        if (!waiting.empty()) {
            return {};
        }
        // There are many different tokens, so this is only for the last one of the text
        const auto prediction = predict(h.slice({{0, 1}, {count - 1, count}}));
        results_.push_back({{text}, prediction.most_likely});
        return prediction.logits.select(0, 0);
    }

    /**
     * @brief Wait for the last results and give each text its most likely token
     *
     * If a text was removed and there is another one in its place, that one first gets the old token, and then its own.
     */
    void fetch_results() {
        for (const auto &[texts, most_likely] : std::exchange(results_, {})) {
            const auto tokens = most_likely.template to<Device::CPU>();
            for (size_t i = 0; i < texts.size(); ++i) {
                if (auto &text = texts_[texts[i]]) {
                    text->most_likely = tokens.at(i);
                }
            }
        }
    }

    /**
     * @brief Read the next part of the waiting prompts, up to the limit for all of them
     */
    void read_prompts() {
        for (size_t left = limits_.prompt_tokens; left > 0 && !waiting_.empty();) {
            const size_t text = waiting_.front();
            const size_t count = std::min(left, texts_[text]->waiting.size());
            read_waiting(text, count);
            left -= count;
        }
    }

    /**
     * @brief Let a text wait for the model to read these tokens
     */
    void add_waiting(const size_t text, const std::span<const size_t> tokens) {
        auto &waiting = texts_[text]->waiting;
        if (waiting.empty()) {
            waiting_.push_back(text);
        }
        waiting.insert(waiting.end(), tokens.begin(), tokens.end());
    }

    void check_tokens(const size_t before, const std::span<const size_t> tokens) const {
        if (tokens.empty() || tokens.size() > limits_.context_size - before) {
            throw std::length_error("QwenGenerator: there are no tokens, or more than fit into the context");
        }
        for (const size_t token : tokens) {
            if (token >= model_.config.vocab_size) {
                throw std::out_of_range(std::format("QwenGenerator: there is no token {}", token));
            }
        }
    }

  public:
    explicit QwenGenerator(const QwenModel<T, D, InProducts> &model, const QwenLimits &limits = {})
        : model_(model), limits_(limits), rotations_(make_rotations<T, D>(model.config, limits.context_size)),
          texts_(limits.max_texts) {
        if (limits.max_texts == 0 || limits.prompt_tokens == 0) {
            throw std::invalid_argument("QwenGenerator: the limits can't be 0");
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
     * @brief Start a text with these tokens. decode() will read them.
     *
     * @return Its number. After remove(), another text can get the same one.
     */
    size_t add(const std::span<const size_t> prompt) {
        const auto place = std::ranges::find_if(texts_, [](const auto &text) { return !text; });
        if (place == texts_.end()) {
            throw std::length_error(std::format("QwenGenerator: there are already {} texts", limits_.max_texts));
        }
        check_tokens(0, prompt);
        place->emplace();
        const auto text = static_cast<size_t>(place - texts_.begin());
        add_waiting(text, prompt);
        return text;
    }

    /**
     * @brief Continue a text with these tokens, and read them immediately
     *
     * @return How likely each token is to come next, as logits. The next call of any method can change them.
     */
    Tensor<T, D> append(const size_t text, const std::span<const size_t> tokens) {
        check_tokens(size(text), tokens);
        no_grad ng_;
        add_waiting(text, tokens);
        return read_waiting(text, texts_[text]->waiting.size());
    }

    /**
     * @brief Continue each text with its most likely next token. Every text needs space for one more.
     *
     * The GPU then already computes the tokens after them, while the CPU can use these. This also reads a part of the
     * prompts that are waiting. If all texts are waiting, it reads until the first one is ready.
     *
     * @return The new token of each text that isn't waiting
     */
    std::vector<NewToken> decode() {
        no_grad ng_;
        while (!waiting_.empty() && waiting_.size() == num_texts()) {
            read_prompts();
        }
        fetch_results();
        std::vector<NewToken> out;
        std::vector<size_t> texts;
        std::vector<size_t> tokens;
        for (size_t i = 0; i < texts_.size(); ++i) {
            if (texts_[i] && texts_[i]->waiting.empty()) {
                const size_t token = texts_[i]->most_likely;
                check_tokens(texts_[i]->size, {&token, 1});
                out.push_back({i, token});
                texts.push_back(i);
                tokens.push_back(token);
            }
        }
        if (!texts.empty()) {
            add_one_each(texts, tokens);
        }
        read_prompts();
        return out;
    }

    /**
     * @brief The token that most likely comes next, which decode() would add. Waits until all tokens of the text are
     *        read.
     */
    size_t most_likely(const size_t text) {
        size(text); // Throws if there is no such text
        no_grad ng_;
        if (!texts_[text]->waiting.empty()) {
            read_waiting(text, texts_[text]->waiting.size());
        }
        fetch_results();
        return texts_[text]->most_likely;
    }

    size_t num_texts() const {
        return static_cast<size_t>(std::ranges::count_if(texts_, [](const auto &text) { return text.has_value(); }));
    }

    /**
     * @brief The number of tokens of a text
     */
    size_t size(const size_t text) const {
        if (text >= texts_.size() || !texts_[text]) {
            throw std::out_of_range(std::format("QwenGenerator: there is no text {}", text));
        }
        return texts_[text]->size + texts_[text]->waiting.size();
    }

    /**
     * @brief Forget a text, so that there is space for another one
     */
    void remove(const size_t text) {
        size(text); // Throws if there is no such text
        std::erase(waiting_, text);
        texts_[text].reset();
    }
};
