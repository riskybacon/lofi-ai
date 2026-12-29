/**
 * @brief Continues texts with Qwen3, one token at a time
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <format>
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
    /**
     * @brief How many tokens of prompts decode() reads at most, while other texts wait for it
     *
     * With fewer, there are shorter breaks between the tokens of the other texts, but new texts have to wait longer.
     */
    size_t prompt_tokens = 1024;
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
        size_t most_likely = 0;      //< The next one after all of them, if none are waiting
    };
    std::vector<std::optional<Text>> texts_; //< The text in each place, if there is one
    std::vector<size_t> prompts_;            //< The texts with several waiting tokens, in the order in which they came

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

    /**
     * @param h The rows of the model for the last token of some texts
     */
    Prediction predict(const Tensor<InProducts, D> &h) const {
        const auto logits = model_.logits(h);
        return {logits, logits.argmax(1)};
    }

    /**
     * @brief What the model knows about each of these tokens, see TokenHeads
     *
     * It gets them like the tokens of one text, so that their products with the weights are one product of matrices.
     */
    Tensor<InProducts, D> read_tokens(const Tensor<size_t, D> &tokens, const Tensor<size_t, D> &positions,
                                      const Tensor<size_t, D> &places, const TokenGroups<D> &groups = {}) {
        return model_(tokens.view({1, tokens.size()}),
                      {.cos = rotations_.cos[positions],
                       .sin = rotations_.sin[positions],
                       .position = positions,
                       .place = places,
                       .groups = groups},
                      caches_)
            .select(0, 0);
    }

    /**
     * @brief The next waiting tokens of a text
     */
    struct Part {
        size_t text;
        size_t count;
    };

    struct Result {
        std::vector<size_t> texts;
        Prediction prediction; //< With a row for each of these texts, and maybe more
    };

    /**
     * @brief Read parts of different texts in one pass through the model, so that they share the reads of the weights
     *
     * @return For the texts that have no more waiting tokens, and maybe others
     */
    Result read(std::vector<Part> parts) {
        // First the ones with a single token, see TokenHeads
        const auto longer = std::ranges::stable_partition(parts, [](const Part &part) { return part.count == 1; });
        const size_t num_single = parts.size() - longer.size();
        std::vector<size_t> tokens;
        std::vector<size_t> positions;
        std::vector<size_t> places;
        std::vector<size_t> counts; // Of the longer parts
        std::vector<size_t> texts;  // That have no more waiting tokens
        std::vector<size_t> last;   // Their last token here
        for (const auto &[text, count] : parts) {
            auto &[size, waiting, most_likely] = *texts_[text];
            for (size_t i = 0; i < count; ++i) {
                tokens.push_back(waiting[i]);
                positions.push_back(size++);
                places.push_back(text);
            }
            waiting.erase(waiting.begin(), waiting.begin() + static_cast<ssize_t>(count));
            if (count > 1) {
                counts.push_back(count);
            }
            if (waiting.empty()) {
                texts.push_back(text);
                last.push_back(tokens.size() - 1);
            }
        }
        const auto to_tensor = [](const std::vector<size_t> &x) { return Tensor<size_t>({x.size()}, x); };
#ifdef RUN_ON_GPU
        if (counts.empty()) {
            auto &graph =
                *std::ranges::find_if(graphs_, [&](const Graph &x) { return x.places.size() >= parts.size(); });
            texts = places;
            // The other rows compute something that nobody needs. They write to places without a text, or behind a text
            // that still waits for its next tokens, which will replace it.
            for (size_t place = 0; places.size() < graph.places.size(); ++place) {
                if (!std::ranges::contains(texts, place)) {
                    tokens.push_back(0);
                    positions.push_back(texts_[place] ? texts_[place]->size : 0);
                    places.push_back(place);
                }
            }
            graph.tokens.copy_from(to_tensor(tokens));
            graph.positions.copy_from(to_tensor(positions));
            graph.places.copy_from(to_tensor(places));
            graph.graph->run();
            return {texts, graph.prediction};
        }
#endif
        const auto h = read_tokens(to_tensor(tokens).template to<D>(), to_tensor(positions).template to<D>(),
                                   to_tensor(places).template to<D>(), TokenGroups<D>(num_single, counts));
        if (texts.empty()) {
            return {};
        }
        // There are many different tokens, so this is only for the last token of each text
        return {texts, predict(h[to_tensor(last).template to<D>()])};
    }

    /**
     * @brief Wait for the GPU, and give each text its most likely token
     */
    void finish(const Result &result) {
        if (result.texts.empty()) {
            return;
        }
        const auto tokens = result.prediction.most_likely.template to<Device::CPU>();
        for (size_t i = 0; i < result.texts.size(); ++i) {
            texts_[result.texts[i]]->most_likely = tokens.at(i);
        }
    }

    /**
     * @brief Read all waiting tokens of a text
     *
     * @return How likely each token is to come next, as logits
     */
    Tensor<T, D> read_all(const size_t text) {
        std::erase(prompts_, text);
        const Result result = read({{text, texts_[text]->waiting.size()}});
        finish(result);
        return result.prediction.logits.select(0, 0);
    }

    /**
     * @brief Read one token of each text that waits with one, and the next parts of the prompts
     */
    void read_next() {
        std::vector<Part> parts;
        for (size_t i = 0; i < texts_.size(); ++i) {
            if (texts_[i] && texts_[i]->waiting.size() == 1) {
                parts.push_back({i, 1});
            }
        }
        for (size_t left = limits_.prompt_tokens; left > 0 && !prompts_.empty();) {
            const size_t text = prompts_.front();
            const size_t waiting = texts_[text]->waiting.size();
            const size_t count = std::min(left, waiting);
            parts.push_back({text, count});
            if (waiting - count > 1) {
                break; // The next part of this prompt is for the next step
            }
            prompts_.erase(prompts_.begin());
            left -= count;
        }
        if (!parts.empty()) {
            finish(read(std::move(parts)));
        }
    }

    /**
     * @brief Let a text wait for the model to read these tokens
     */
    void add_waiting(const size_t text, const std::span<const size_t> tokens) {
        auto &waiting = texts_[text]->waiting;
        waiting.insert(waiting.end(), tokens.begin(), tokens.end());
        if (waiting.size() > 1 && !std::ranges::contains(prompts_, text)) {
            prompts_.push_back(text);
        }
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
            graph.graph.emplace(
                [&] { graph.prediction = predict(read_tokens(graph.tokens, graph.positions, graph.places)); });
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
        return read_all(text);
    }

    /**
     * @brief Continue each text with its most likely next token. Every text needs space for one more.
     *
     * This also reads a part of the prompts that are waiting. If all texts are waiting, it reads until the first one is
     * ready. The model reads the new tokens in the next call, so a text that ends here can be removed without that.
     *
     * @return The new token of each text that isn't waiting
     */
    std::vector<NewToken> decode() {
        no_grad ng_;
        for (size_t i = 0; i < texts_.size(); ++i) {
            if (texts_[i] && size(i) >= limits_.context_size) {
                throw std::length_error(std::format("QwenGenerator: text {} has no space for another token", i));
            }
        }
        std::vector<NewToken> out;
        while (out.empty() && num_texts() > 0) {
            read_next();
            for (size_t i = 0; i < texts_.size(); ++i) {
                if (texts_[i] && texts_[i]->waiting.empty()) {
                    out.push_back({i, texts_[i]->most_likely});
                    add_waiting(i, {&out.back().token, 1});
                }
            }
        }
        return out;
    }

    /**
     * @brief The token that most likely comes next, which decode() would add. First reads all tokens of the text.
     */
    size_t most_likely(const size_t text) {
        size(text); // Throws if there is no such text
        no_grad ng_;
        if (!texts_[text]->waiting.empty()) {
            read_all(text);
        }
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
        std::erase(prompts_, text);
        texts_[text].reset();
    }
};
