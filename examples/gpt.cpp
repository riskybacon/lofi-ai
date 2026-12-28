/**
 * @brief Trains a small GPT on a text, one character at a time, and lets it write
 *
 * Usage: gpt TEXT_FILE [number of steps]
 *
 * README.md says where to get the plays of Shakespeare. It trains on the first 90% of the text and is
 * tested on the rest. The model has 818,241 parameters for the 65 characters of Shakespeare.
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <examples/gpt.hpp>
#include <lofi/optim.hpp>

constexpr size_t context_size = 64;
constexpr size_t batch_size = 12;
constexpr size_t warmup_steps = 100;
constexpr float max_learning_rate = 2e-3;
constexpr float min_learning_rate = 1e-4;

using Tokens = Tensor<size_t>;

/**
 * @brief Read a file, or return an error message
 */
std::expected<std::string, std::string> read_text(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::unexpected(std::format("Can't read `{}`", path.string()));
    }
    std::string text(std::istreambuf_iterator<char>(file), {});
    if (text.size() < 10 * (context_size + 1)) {
        return std::unexpected(std::format("`{}` is too short to train on 90% and test on the rest", path.string()));
    }
    return text;
}

/**
 * @brief Gives each different character of a text a number
 */
class Vocabulary {
    std::string characters_;
    std::array<size_t, 256> tokens_{};

  public:
    explicit Vocabulary(std::string text) : characters_(std::move(text)) {
        std::ranges::sort(characters_);
        const auto rest = std::ranges::unique(characters_);
        characters_.erase(rest.begin(), rest.end());
        for (size_t i = 0; i < characters_.size(); ++i) {
            tokens_[static_cast<unsigned char>(characters_[i])] = i;
        }
    }

    size_t size() const { return characters_.size(); }

    char decode(const size_t token) const { return characters_.at(token); }

    std::vector<size_t> encode(const std::string_view text) const {
        std::vector<size_t> out;
        std::ranges::transform(text, std::back_inserter(out),
                               [this](const char c) { return tokens_[static_cast<unsigned char>(c)]; });
        return out;
    }
};

struct Batch {
    Tokens tokens;
    Tokens next_tokens;
};

/**
 * @brief Pieces of a text, with context_size tokens each
 */
Batch make_batch(const std::span<const size_t> text, const std::span<const size_t> starts) {
    Batch out{Tokens({starts.size(), context_size}), Tokens({starts.size(), context_size})};
    for (size_t i = 0; i < starts.size(); ++i) {
        const auto piece = text.subspan(starts[i], context_size + 1);
        std::ranges::copy(piece.first(context_size), out.tokens.select(0, i).begin());
        std::ranges::copy(piece.last(context_size), out.next_tokens.select(0, i).begin());
    }
    return out;
}

/**
 * @brief The mean loss over a whole text
 */
float evaluate(const Gpt<float> &model, const std::span<const size_t> text) {
    no_grad ng_;
    const size_t num_pieces = (text.size() - 1) / context_size;
    const size_t pieces_per_batch = 64;

    float sum = 0;
    for (size_t first = 0; first < num_pieces; first += pieces_per_batch) {
        std::vector<size_t> starts;
        for (size_t i = first; i < std::min(num_pieces, first + pieces_per_batch); ++i) {
            starts.push_back(i * context_size);
        }
        const auto [tokens, next_tokens] = make_batch(text, starts);
        sum += model.loss(tokens, next_tokens).item() * static_cast<float>(starts.size());
    }
    return sum / static_cast<float>(num_pieces);
}

/**
 * @brief Let the model continue a text
 *
 * @param temperature Below 1, it prefers likely characters even more
 */
std::string write_text(const Gpt<float> &model, const Vocabulary &vocabulary, const std::string_view start,
                       const size_t length, const float temperature, std::mt19937 &gen) {
    no_grad ng_;
    std::string out(start);
    std::vector<size_t> text = vocabulary.encode(start);
    for (size_t i = 0; i < length; ++i) {
        const size_t num_tokens = std::min(text.size(), context_size);
        const Tokens tokens({1, num_tokens}, std::vector(text.end() - num_tokens, text.end()));
        const auto last_logits = model(tokens).select(1, num_tokens - 1).select(0, 0);
        const auto probabilities = (last_logits / temperature).softmax(0);

        std::discrete_distribution<size_t> dist(probabilities.begin(), probabilities.end());
        text.push_back(dist(gen));
        out += vocabulary.decode(text.back());
    }
    return out;
}

/**
 * @brief Increases at first, and then decreases like a cosine
 */
float learning_rate(const size_t step, const size_t num_steps) {
    if (step < warmup_steps) {
        return max_learning_rate * static_cast<float>(step + 1) / warmup_steps;
    }
    const float progress = static_cast<float>(step - warmup_steps) / static_cast<float>(num_steps - warmup_steps);
    const float cosine = std::cos(std::numbers::pi_v<float> * progress);
    return min_learning_rate + (max_learning_rate - min_learning_rate) * 0.5f * (1 + cosine);
}

void run(const std::string &text, const size_t num_steps) {
    const Vocabulary vocabulary(text);
    const std::vector<size_t> all = vocabulary.encode(text);
    const auto training = std::span(all).first(all.size() * 9 / 10);
    const auto validation = std::span(all).subspan(training.size());

    std::mt19937 init_gen(42);
    const Gpt<float> model({.vocab_size = vocabulary.size(), .context_size = context_size}, init_gen);
    const auto parameters = model.parameters();
    Adam<float> adam(parameters, {.beta2 = 0.99});

    size_t num_parameters = 0;
    for (const auto &parameter : parameters) {
        num_parameters += parameter.size();
    }
    std::cout << std::format("{} characters, {} different ones, {} parameters\n", all.size(), vocabulary.size(),
                             num_parameters)
              << std::format("untrained: validation loss {:.4f}", evaluate(model, validation)) << std::endl;

    std::mt19937 gen(1337);
    std::uniform_int_distribution<size_t> random_start(0, training.size() - context_size - 1);
    std::vector<size_t> starts(batch_size);

    const size_t steps_per_report = std::max<size_t>(1, num_steps / 12);
    const auto start_time = std::chrono::steady_clock::now();
    float loss_sum = 0;
    for (size_t step = 0; step < num_steps; ++step) {
        std::ranges::generate(starts, [&]() { return random_start(gen); });
        const auto [tokens, next_tokens] = make_batch(training, starts);

        const auto loss = model.loss(tokens, next_tokens);
        loss.zero_grad();
        loss.backward();
        adam.step(learning_rate(step, num_steps));

        loss_sum += loss.item();
        if ((step + 1) % steps_per_report == 0) {
            const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start_time;
            std::mt19937 text_gen(1);
            std::cout << std::format("step {}: training loss {:.4f}, validation loss {:.4f}, {:.0f} s\n", step + 1,
                                     loss_sum / static_cast<float>(steps_per_report), evaluate(model, validation),
                                     seconds.count())
                      << write_text(model, vocabulary, "\n", 200, 0.8, text_gen) << "\n"
                      << std::endl;
            loss_sum = 0;
        }
    }

    std::cout << "----------------" << write_text(model, vocabulary, "\n", 2000, 0.8, gen) << std::endl;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " TEXT_FILE [number of steps]" << std::endl;
        return 1;
    }
    const auto text = read_text(argv[1]);
    if (!text) {
        std::cerr << text.error() << std::endl;
        return 1;
    }
    run(*text, argc > 2 ? std::stoul(argv[2]) : 10000);
    return 0;
}
