/**
 * @brief Trains a GPT with the start values and batches that compare_training.py writes to stdin
 *
 * Prints the loss of each step, and then all elements of the parameters.
 */
#include <algorithm>
#include <format>
#include <iostream>
#include <random>
#include <stdexcept>

#include <examples/gpt.hpp>
#include <lofi/optim.hpp>

template <typename T>
T read() {
    T value;
    if (!(std::cin >> value)) {
        throw std::runtime_error("The input ends too early");
    }
    return value;
}

Tensor<size_t> read_tokens(const size_t batch, const size_t tokens) {
    const Tensor<size_t> out({batch, tokens});
    std::ranges::generate(out, read<size_t>);
    return out;
}

int main() {
    const GptConfig config{.vocab_size = read<size_t>(),
                           .context_size = read<size_t>(),
                           .channels = read<size_t>(),
                           .heads = read<size_t>(),
                           .layers = read<size_t>()};
    const auto num_steps = read<size_t>();
    const auto batch = read<size_t>();
    const auto learning_rate = read<double>();

    std::mt19937 gen;
    const Gpt<double> model(config, gen);
    const auto parameters = model.parameters();
    for (const auto &parameter : parameters) {
        std::ranges::generate(parameter, read<double>);
    }

    Adam<double> adam(parameters);
    for (size_t step = 0; step < num_steps; ++step) {
        const auto tokens = read_tokens(batch, config.context_size);
        const auto next_tokens = read_tokens(batch, config.context_size);
        const auto loss = model.loss(tokens, next_tokens);
        std::cout << std::format("{}\n", loss.item());
        loss.zero_grad();
        loss.backward();
        adam.step(learning_rate);
    }
    for (const auto &parameter : parameters) {
        for (const double x : parameter) {
            std::cout << std::format("{}\n", x);
        }
    }
    return 0;
}
