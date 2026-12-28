/**
 * @brief Trains a model on names.txt, so that it can make up new names
 *
 * The model sees the last characters of a name, and predicts the next one. This is what the models of
 * makemore (https://github.com/karpathy/makemore) do.
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <concepts>
#include <format>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <lofi/graphviz.hpp>
#include <lofi/nn.hpp>

// Token 0 is the start and the end of a name, and the others are the letters
constexpr size_t num_tokens = 27;

inline size_t encode(const char c) { return c == '.' ? 0 : static_cast<size_t>(c - 'a') + 1; }
inline char decode(const size_t token) { return token == 0 ? '.' : static_cast<char>('a' + token - 1); }

inline std::vector<std::string> read_names() {
    const std::string path = std::string(PROJECT_SOURCE_DIR) + "/examples/names.txt";
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error(std::format("Can't read `{}`", path));
    }
    std::vector<std::string> names;
    for (std::string name; file >> name;) {
        names.push_back(name);
    }
    return names;
}

/**
 * @brief Names to train with, to choose between models, and to test the final one
 */
struct SplitNames {
    std::vector<std::string> training;
    std::vector<std::string> validation;
    std::vector<std::string> test;
};

/**
 * @brief All names in a random order: 80% for training, and 10% each for validation and test
 */
inline SplitNames split_names(std::mt19937 &gen) {
    auto names = read_names();
    std::ranges::shuffle(names, gen);
    const auto first = names.begin() + static_cast<std::ptrdiff_t>(0.8 * static_cast<double>(names.size()));
    const auto second = names.begin() + static_cast<std::ptrdiff_t>(0.9 * static_cast<double>(names.size()));
    return {{names.begin(), first}, {first, second}, {second, names.end()}};
}

struct Dataset {
    Tensor<size_t> contexts;    //< (examples, context_size), with the tokens before the next one
    Tensor<size_t> next_tokens; //< (examples)

    size_t size() const { return next_tokens.size(); }
};

/**
 * @brief One example for each character of the names, and for the end of each name
 */
inline Dataset make_dataset(const std::span<const std::string> names, const size_t context_size) {
    std::vector<size_t> contexts;
    std::vector<size_t> next_tokens;
    for (const auto &name : names) {
        std::vector<size_t> context(context_size);
        for (const char c : name + '.') {
            contexts.insert(contexts.end(), context.begin(), context.end());
            next_tokens.push_back(encode(c));
            context.erase(context.begin());
            context.push_back(next_tokens.back());
        }
    }
    const size_t n = next_tokens.size();
    return {Tensor<size_t>({n, context_size}, contexts), Tensor<size_t>({n}, next_tokens)};
}

/**
 * @brief The mean loss over a dataset. The model must not learn anything from it.
 */
template <std::derived_from<Module> Model>
float evaluate(Model &model, const Dataset &data) {
    no_grad ng_;
    model.eval();
    const float loss = cross_entropy(model(data.contexts), data.next_tokens).item();
    model.train();
    return loss;
}

/**
 * @brief Train with 80% of the names, and test with others that the model has never seen
 *
 * @param model A Module that returns one row of logits for each context, with a constant context_size
 * @param name The graph of the model is drawn to a file with this name
 */
template <std::derived_from<Module> Model>
void train(Model &model, const std::string &name, std::mt19937 &gen) {
    const auto names = split_names(gen);
    const auto training = make_dataset(names.training, model.context_size);
    const auto validation = make_dataset(names.validation, model.context_size);
    const auto test = make_dataset(names.test, model.context_size);

    size_t num_parameters = 0;
    for (const auto &parameter : model.parameters()) {
        num_parameters += parameter.size();
    }
    std::cout << std::format("{} examples for training, {} for validation, {} for the test, {} parameters",
                             training.size(), validation.size(), test.size(), num_parameters)
              << std::endl;

    const size_t num_steps = 100000;
    const size_t batch_size = 64;
    const size_t steps_per_report = 5000;
    float learning_rate = 0.1;
    float loss_sum = 0;
    auto start = std::chrono::steady_clock::now();
    for (size_t step = 1; step <= num_steps; ++step) {
        const auto batch = Tensor<size_t>::randint(0, training.size(), {batch_size}, gen);
        const auto loss = cross_entropy(model(training.contexts[batch]), training.next_tokens[batch]);
        if (step == 1) {
            draw_graph(loss, name, "TB");
        }
        loss.zero_grad();
        loss.backward();
        {
            no_grad ng_;
            for (auto &parameter : model.parameters()) {
                parameter -= learning_rate * parameter.grad();
            }
        }

        loss_sum += loss.item();
        if (step == num_steps / 2 || step == num_steps * 3 / 4) {
            learning_rate *= 0.1f;
        }
        if (step % steps_per_report == 0) {
            const std::chrono::duration<double, std::micro> duration = std::chrono::steady_clock::now() - start;
            std::cout << std::format("step {}: training loss {:.4f}, validation loss {:.4f}, {:.0f} us per step", step,
                                     loss_sum / steps_per_report, evaluate(model, validation),
                                     duration.count() / steps_per_report)
                      << std::endl;
            loss_sum = 0;
            start = std::chrono::steady_clock::now();
        }
    }
    std::cout << std::format("test loss {:.4f}", evaluate(model, test)) << std::endl;
}

/**
 * @brief Let the model make up names
 */
template <std::derived_from<Module> Model>
void write_names(Model &model, const size_t num_names, std::mt19937 &gen) {
    no_grad ng_;
    model.eval();
    for (size_t i = 0; i < num_names; ++i) {
        std::vector<size_t> context(model.context_size);
        std::string name;
        do {
            const auto probabilities = model(Tensor<size_t>({1, context.size()}, context)).softmax(1);
            std::discrete_distribution<size_t> dist(probabilities.begin(), probabilities.end());
            context.erase(context.begin());
            context.push_back(dist(gen));
            name += decode(context.back());
        } while (context.back() != 0 && name.size() < 100);
        std::cout << name << "\n";
    }
    std::cout << std::flush;
}
