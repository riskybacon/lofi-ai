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

#include <examples/device.hpp>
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

Tensor<size_t, device> read_tokens(const size_t batch, const size_t tokens) {
    const Tensor<size_t> out({batch, tokens});
    std::ranges::generate(out, read<size_t>);
    return out.to<device>();
}

int main() {
#ifdef RUN_ON_GPU
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) != cudaSuccess || num_gpus == 0) {
        return 77; // Skips the test
    }
#endif
    const GptConfig config{.vocab_size = read<size_t>(),
                           .context_size = read<size_t>(),
                           .channels = read<size_t>(),
                           .heads = read<size_t>(),
                           .layers = read<size_t>(),
                           .dropout = read<double>()};
    const auto num_steps = read<size_t>();
    const auto batch = read<size_t>();
    const auto learning_rate = read<double>();
    const auto weight_decay = read<double>();
    const auto max_norm = read<double>();

    std::mt19937 gen;
    Gpt<double, device> model(config, gen);
    const auto parameters = model.parameters();
    for (auto parameter : parameters) {
        no_grad ng_;
        const Tensor<double> values(parameter.extents());
        std::ranges::generate(values, read<double>);
        parameter.fill_value(0);
        parameter += values.to<device>();
    }

    Adam<double, device> adam(parameters, {.weight_decay = weight_decay});
    gen.seed(0); // PyTorch calculates the same random numbers for dropout
    for (size_t step = 0; step < num_steps; ++step) {
        model.train(step % 2 == 1); // Every second step has no dropout
        const auto tokens = read_tokens(batch, config.context_size);
        const auto next_tokens = read_tokens(batch, config.context_size);
        const auto loss = model.loss(tokens, next_tokens);
        std::cout << std::format("{}\n", loss.item());
        loss.zero_grad();
        loss.backward();
        clip_grad_norm(parameters, max_norm);
        adam.step(learning_rate);
    }
    for (const auto &parameter : parameters) {
        for (const double x : parameter.to<Device::CPU>()) {
            std::cout << std::format("{}\n", x);
        }
    }
    return 0;
}
